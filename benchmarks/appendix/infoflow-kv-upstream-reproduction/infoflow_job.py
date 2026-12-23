"""Databricks job: reproduce InfoFlow KV's Qwen3-14B result with the authors' code.

Runs named steps on a single-GPU node whose local disk persists between jobs:

- ``setup``: verify and unpack the upstream archive into ``upstream`` and, with the
  Qwen3-4B patch applied, into ``upstream-4b``; build a uv-managed Python 3.10
  virtualenv with the authors' pinned versions; snapshot Qwen/Qwen3-14B and
  Qwen/Qwen3-4B-Instruct-2507 at their pinned revisions; and place LongBench's four
  files, checked by SHA-256, in both copies' ``llm/inputs``.
- ``pilot``: every arm on the first 20 examples of each dataset, with Qwen3-14B.
- ``probe``: every arm on NarrativeQA's three longest stories, with Qwen3-14B.
- ``eval``: every arm on all 200 examples of each dataset, with Qwen3-14B.
- ``eval_narrativeqa_truncated``: NarrativeQA with each story cut to its first
  32,768 tokens by the harness's ``max_context_tokens``, for the pre-registered
  fallback only.
- ``eval4b``, ``eval4b_nosink``: the patched copy with Qwen3-4B-Instruct-2507, with
  and without the sink token.

Each run is ``scripts/inference_with_recompute_kv.py`` with a generated config.
After each run the per-example F1 scores and timings of each arm, without any text,
are mirrored with logs and status to --output-dir on a Unity Catalog Volume.
Predictions stay on the node; none of them is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

UPSTREAM_COMMIT = "725b75cc44870513c79fa7450944df2fd62f37e5"
MODELS = {
    "qwen3-14b": ("Qwen/Qwen3-14B", "40c069824f4251a91eefaf281ebe4c544efd3e18"),
    "qwen3-4b-instruct-2507": ("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"),
}
PYTHON_VERSION = "3.10"
UV_VERSION = "0.13.14"
TORCH_INDEX = "https://download.pytorch.org/whl/cu121"
FLASHINFER_INDEX = "https://flashinfer.ai/whl/cu121/torch2.4/"
FLASH_ATTN_WHEEL = (
    "https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/"
    "flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl"
)
REQUIREMENTS = (
    "torch==2.4.0", "transformers==4.53.0", "accelerate==1.10.0", "numpy==1.26.4", "pyyaml==6.0.2",
    "tqdm==4.67.1", "rouge-score==0.1.2", "nltk==3.9.1", "einops==0.8.1",
)
DATASETS = ("2wikimqa", "hotpotqa", "musique", "narrativeqa")
LONGBENCH_SHA256 = {
    "2wikimqa": "dda279cf93a99e1e5bfa3291fb199fd55978d10a1feb31822953cf77a1742e37",
    "hotpotqa": "a0005ab2a1bc2ac3a70352dccbf96cccc4e0aac6bb677f6a55180fa51b92ef6f",
    "musique": "4ac69b91281c4ec6b21316cb7282e83fb6b4dda04fc68480bb8d8ed1e19ff7bd",
    "narrativeqa": "0fb8d08ba5cdad4b74244224b0dc2e8b41ee6b850d954a13eb2d282621ce2f71",
}
STRATEGIES = (
    {"name": "baseline"},
    {"name": "no_recompute"},
    {"name": "guided_recompute", "method": "norm"},
    {"name": "cacheblend"},
)
ARM_KEYS = ("baseline", "no_recompute", "guided_recompute_norm", "cacheblend")
PILOT_EXAMPLES = 20
PROBE_STORIES = 3
TRUNCATED_CONTEXT_TOKENS = 32768
STEPS = ("setup", "pilot", "probe", "eval", "eval_narrativeqa_truncated", "eval4b", "eval4b_nosink")


def run_config(dataset: str, model_dir: str, output_dir: str, *, num_samples: int | None, max_context_tokens: int | None = None) -> dict:
    """The authors' config for one run: passage split, a 15% budget, layers 22-25, 32 new tokens."""

    config = {
        "models": [model_dir],
        "dataset": dataset,
        "device": "cuda:0",
        "top_p": 0.15,
        "lego_k": 5,
        "batch_size": 1,
        "default_split": True,
        "chunk_size": 1024,
        "layer_indices": None,
        "max_new_tokens": 32,
        "num_samples": num_samples,
        "warmup_samples": 1,
        "output_dir": output_dir,
        "strategies": [dict(strategy) for strategy in STRATEGIES],
    }
    if max_context_tokens is not None:
        config["max_context_tokens"] = max_context_tokens
    return config


def step_runs(step: str) -> list[dict]:
    """Each run of a step: its label, copy, model, dataset, sample limit, working directory, and environment."""

    if step == "pilot":
        return [{"label": f"pilot-{d}", "copy": "upstream", "model": "qwen3-14b", "dataset": d, "num_samples": PILOT_EXAMPLES,
                 "cwd": "llm", "env": {}} for d in DATASETS]
    if step == "probe":
        return [{"label": "probe-narrativeqa", "copy": "upstream", "model": "qwen3-14b", "dataset": "narrativeqa",
                 "num_samples": None, "cwd": "probe", "env": {}}]
    if step == "eval":
        return [{"label": f"eval-{d}", "copy": "upstream", "model": "qwen3-14b", "dataset": d, "num_samples": None,
                 "cwd": "llm", "env": {}} for d in DATASETS]
    if step == "eval_narrativeqa_truncated":
        return [{"label": "eval-narrativeqa-truncated", "copy": "upstream", "model": "qwen3-14b", "dataset": "narrativeqa",
                 "num_samples": None, "cwd": "llm", "env": {}, "max_context_tokens": TRUNCATED_CONTEXT_TOKENS}]
    if step in ("eval4b", "eval4b_nosink"):
        env = {"INFOFLOW_NO_THINK": "1", **({"INFOFLOW_NO_SINK": "1"} if step == "eval4b_nosink" else {})}
        variant = "nosink" if step == "eval4b_nosink" else "sink"
        return [{"label": f"eval4b-{variant}-{d}", "copy": "upstream-4b", "model": "qwen3-4b-instruct-2507", "dataset": d,
                 "num_samples": None, "cwd": "llm", "env": env} for d in DATASETS]
    raise ValueError(f"{step} has no runs")


def probe_rows(lines: list[str], count: int = PROBE_STORIES) -> list[str]:
    """NarrativeQA's longest stories by LongBench's ``length`` field, longest first, ties in file order."""

    ranked = sorted(range(len(lines)), key=lambda index: (-int(json.loads(lines[index])["length"]), index))
    return [lines[index] for index in ranked[:count]]


def sanitized_scores(results: list[dict], input_lines: list[str], *, warmup: int) -> list[dict]:
    """Per-example F1 and timings, joined to LongBench's ``_id`` by order, with no text."""

    rows = [json.loads(line) for line in input_lines][warmup:warmup + len(results)]
    if len(rows) != len(results):
        raise ValueError("results outnumber the input rows")
    sanitized = []
    for row, result in zip(rows, results, strict=True):
        if result.get("input") != row["input"]:
            raise ValueError(f"result order does not match the inputs at {row['_id']}")
        entry = {"_id": row["_id"], "f1": result["f1_score"]}
        for key, value in result.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool) and (key.endswith("_ms") or key.endswith("_positions") or key == "tokens_generated"):
                entry[key] = value
        sanitized.append(entry)
    return sanitized


def child_env(base: dict[str, str], local: Path, extra: dict[str, str]) -> dict[str, str]:
    env = dict(base)
    if env.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del env["OPENSSL_FORCE_FIPS_MODE"]
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "INFOFLOW_NO_SINK", "INFOFLOW_NO_THINK"):
        env.pop(name, None)
    env.update(HF_HOME=str(local / "hf"), HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false",
               PYTHONUNBUFFERED="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **extra)
    return env


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


class Job:
    """Appends logs locally and mirrors whole files to the Volume, which rejects appends."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.local = Path(args.local_root)
        self.out = self.local / "out" / args.run_label
        self.volume_out = Path(args.output_dir)
        self.status: dict = {"started_at": _now(), "argv": sys.argv[1:], "steps": {}}
        self.lock = threading.RLock()
        for sub in ("env", "logs", "scores"):
            (self.out / sub).mkdir(parents=True, exist_ok=True)

    @property
    def python(self) -> Path:
        return self.local / "venv" / "bin" / "python"

    def save(self, **updates: object) -> None:
        with self.lock:
            self.status.update(updates)
            self.status["updated_at"] = _now()
            (self.out / "status.json").write_text(json.dumps(self.status, indent=1, sort_keys=True))
            self.sync()

    def sync(self) -> None:
        with self.lock:
            try:
                shutil.copytree(self.out, self.volume_out, dirs_exist_ok=True)
            except OSError as error:
                print(f"[{_now()}] sync to {self.volume_out} failed: {error}", flush=True)

    def sh(self, cmd: list[str], *, log: Path, cwd: Path | None = None, env: dict | None = None) -> int:
        with log.open("a", encoding="utf-8") as handle:
            handle.write(f"\n[{_now()}] $ {' '.join(cmd)}\n")
            handle.flush()
            return subprocess.run(cmd, cwd=cwd, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode

    def capture(self, cmd: list[str], *, cwd: Path | None = None, env: dict | None = None) -> str:
        return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, check=True).stdout

    def require(self, cmd: list[str], *, log: Path, cwd: Path | None = None, env: dict | None = None) -> None:
        code = self.sh(cmd, log=log, cwd=cwd, env=env)
        if code:
            raise SystemExit(f"command failed with {code}: {' '.join(cmd)} (see {log.name})")


def setup(job: Job) -> None:
    args = job.args
    log = job.out / "env" / "setup.log"
    query = job.capture(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    job.status["gpu"] = [part.strip() for part in query.splitlines()[0].split(",")]
    marker = job.local / "staged.json"
    staged = json.loads(marker.read_text()) if marker.exists() else {}
    wanted = {"upstream_archive_sha256": args.upstream_archive_sha256, "patch_sha256": args.patch_sha256,
              "longbench_zip_sha256": args.longbench_zip_sha256, "models": MODELS, "python": PYTHON_VERSION,
              "requirements": list(REQUIREMENTS)}
    if staged.get("sources") != wanted:
        sources = {}
        for name, source, digest in (("upstream.tar", args.upstream_archive, args.upstream_archive_sha256),
                                     ("qwen3_4b_instruct.patch", args.patch, args.patch_sha256),
                                     ("longbench-data.zip", args.longbench_zip, args.longbench_zip_sha256)):
            target = job.local / name
            shutil.copyfile(source, target)
            if _sha256_file(target) != digest:
                raise SystemExit(f"{name} SHA-256 differs from the pinned one")
            sources[name] = target
        for copy in ("upstream", "upstream-4b"):
            root = job.local / copy
            shutil.rmtree(root, ignore_errors=True)
            root.mkdir(parents=True)
            with tarfile.open(sources["upstream.tar"]) as tar:
                if tar.pax_headers.get("comment") != UPSTREAM_COMMIT:
                    raise SystemExit("upstream archive is not the pinned commit")
                tar.extractall(root, filter="data")
            with zipfile.ZipFile(sources["longbench-data.zip"]) as archive:
                for dataset in DATASETS:
                    data = archive.read(f"data/{dataset}.jsonl")
                    if hashlib.sha256(data).hexdigest() != LONGBENCH_SHA256[dataset]:
                        raise SystemExit(f"LongBench {dataset}.jsonl differs from its pinned SHA-256")
                    (root / "llm" / "inputs" / f"{dataset}.jsonl").write_bytes(data)
        job.require(["git", "apply", "--verbose", str(sources["qwen3_4b_instruct.patch"])], log=log, cwd=job.local / "upstream-4b")
        uv_root = job.local / "uv"
        job.require([sys.executable, "-m", "pip", "install", "--target", str(uv_root), f"uv=={UV_VERSION}"], log=log)
        uv = str(uv_root / "bin" / "uv")
        uv_env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(job.local / "python"), "UV_CACHE_DIR": str(job.local / "uv-cache")}
        shutil.rmtree(job.local / "venv", ignore_errors=True)
        job.require([uv, "python", "install", PYTHON_VERSION], log=log, env=uv_env)
        job.require([uv, "venv", "--python", PYTHON_VERSION, "--seed", str(job.local / "venv")], log=log, env=uv_env)
        env = child_env(os.environ, job.local, {})
        pip = [str(job.python), "-m", "pip", "install"]
        job.require([*pip, "--upgrade", "pip"], log=log, env=env)
        job.require([*pip, "--extra-index-url", TORCH_INDEX, *REQUIREMENTS], log=log, env=env)
        job.require([*pip, "--no-deps", FLASH_ATTN_WHEEL], log=log, env=env)
        job.require([*pip, "--no-deps", "--extra-index-url", FLASHINFER_INDEX, "flashinfer==0.2.0.post1"], log=log, env=env)
        job.status["pip_check_returncode"] = job.sh([str(job.python), "-m", "pip", "check"], log=log, env=env)
        if job.status["pip_check_returncode"]:
            raise SystemExit("pip check found unmet requirements (see setup.log)")
        script = ("import sys\nfrom huggingface_hub import snapshot_download\n"
                  "print(snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3]))\n")
        for name, (model_id, revision) in MODELS.items():
            job.require([str(job.python), "-c", script, model_id, revision, str(job.local / "models" / name)], log=log, env=env)
        staged["sources"] = wanted
        marker.write_text(json.dumps(staged, indent=1))
    env = child_env(os.environ, job.local, {})
    (job.out / "env" / "pip-freeze.txt").write_text(job.capture([str(job.python), "-m", "pip", "freeze"], env=env))
    probe = ("import json, sys, torch, transformers, flash_attn, flashinfer\nprint(json.dumps({'python': sys.version.split()[0],"
             " 'torch': torch.__version__, 'torch_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(),"
             " 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, 'transformers': transformers.__version__,"
             " 'flash_attn': flash_attn.__version__, 'flashinfer': flashinfer.__version__}))")
    job.status["environment"] = json.loads(job.capture([str(job.python), "-c", probe], env=env).strip().splitlines()[-1])
    if not job.status["environment"]["cuda_available"]:
        raise SystemExit("torch cannot use the GPU")


def prepare_probe(job: Job) -> Path:
    root = job.local / "upstream" / "probe"
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    lines = [line for line in (job.local / "upstream" / "llm" / "inputs" / "narrativeqa.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    (root / "inputs" / "narrativeqa.jsonl").write_text("".join(line + "\n" for line in probe_rows(lines)), encoding="utf-8")
    return root


def collect(job: Job, run: dict, cwd: Path) -> None:
    model_name = Path(job.local / "models" / run["model"]).name
    result_root = cwd / "results" / run["label"] / f"{run['dataset']}_{model_name}"
    input_lines = [line for line in (cwd / "inputs" / f"{run['dataset']}.jsonl").read_text(encoding="utf-8").split("\n") if line.strip()]
    for arm in ARM_KEYS:
        runs = sorted((result_root / f"{run['dataset']}_{arm}").iterdir())
        latest = runs[-1]
        results = json.loads((latest / "results.json").read_text(encoding="utf-8"))
        summary = json.loads((latest / "summary.json").read_text(encoding="utf-8"))
        rows = sanitized_scores(results, input_lines, warmup=1)
        keep = {key: value for key, value in summary.items() if isinstance(value, (int, float, str, type(None))) and key != "model"}
        (job.out / "scores" / f"{run['label']}--{arm}.json").write_text(json.dumps(
            {"run": run["label"], "arm": arm, "dataset": run["dataset"], "model": run["model"], "summary": keep, "rows": rows}, indent=1))


def run_step(job: Job, step: str, datasets: tuple[str, ...] = DATASETS, narrativeqa_max_context_tokens: int | None = None) -> None:
    for run in (run for run in step_runs(step) if run["dataset"] in datasets):
        copy = job.local / run["copy"]
        cwd = prepare_probe(job) if run["cwd"] == "probe" else copy / "llm"
        max_context_tokens = run.get("max_context_tokens")
        if run["dataset"] == "narrativeqa" and narrativeqa_max_context_tokens is not None:
            max_context_tokens = narrativeqa_max_context_tokens
        config = run_config(run["dataset"], str(job.local / "models" / run["model"]), f"results/{run['label']}",
                            num_samples=run["num_samples"], max_context_tokens=max_context_tokens)
        config_path = job.out / "env" / f"{run['label']}.yaml"
        config_path.write_text(json.dumps(config, indent=1))
        env = child_env(os.environ, job.local, run["env"])
        started = time.time()
        job.status["steps"][run["label"]] = {"state": "running", "started_at": _now()}
        job.save()
        code = job.sh([str(job.python), str(copy / "llm" / "scripts" / "inference_with_recompute_kv.py"), str(config_path)],
                      log=job.out / "logs" / f"{run['label']}.log", cwd=cwd, env=env)
        job.status["steps"][run["label"]].update(state="succeeded" if code == 0 else "failed", returncode=code,
                                                 finished_at=_now(), elapsed_s=round(time.time() - started, 1))
        if code == 0:
            collect(job, run, cwd)
        job.save()
        if code:
            raise SystemExit(f"{run['label']} failed with {code}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", required=True, help=f"comma-separated, from {', '.join(STEPS)}")
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--upstream-archive", required=True)
    parser.add_argument("--upstream-archive-sha256", required=True)
    parser.add_argument("--patch", required=True)
    parser.add_argument("--patch-sha256", required=True)
    parser.add_argument("--longbench-zip", required=True)
    parser.add_argument("--longbench-zip-sha256", required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS), help="datasets each step runs, comma-separated")
    parser.add_argument("--narrativeqa-max-context-tokens", type=int, help="truncate every NarrativeQA run's stories to this many tokens")
    parser.add_argument("--local-root", default="/local_disk0/infoflow-repro")
    parser.add_argument("--sync-interval-s", type=float, default=600.0)
    args = parser.parse_args()
    steps = args.steps.split(",")
    if not steps or any(step not in STEPS for step in steps):
        raise SystemExit(f"--steps must name steps from {STEPS}")
    datasets = tuple(args.datasets.split(","))
    if not datasets or any(dataset not in DATASETS for dataset in datasets):
        raise SystemExit(f"--datasets must name datasets from {DATASETS}")
    job = Job(args)

    def periodic_sync() -> None:
        while True:
            time.sleep(args.sync_interval_s)
            job.sync()

    threading.Thread(target=periodic_sync, daemon=True).start()
    try:
        for step in steps:
            job.save(phase=step)
            if step == "setup":
                setup(job)
            else:
                run_step(job, step, datasets, args.narrativeqa_max_context_tokens)
        job.save(phase="complete", finished_at=_now())
        return 0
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
