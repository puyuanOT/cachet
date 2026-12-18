"""Databricks job: reproduce Attuner's Qwen3-4B results with the authors' code.

Runs named steps on a single-GPU node whose local disk persists between jobs:

- ``setup``: verify and unpack the upstream archive, apply the position-ablation
  patch to a separate copy, build a uv-managed Python 3.11 virtualenv with the
  README's installs, and snapshot Qwen/Qwen3-4B at the pinned revision.
- ``prepare``: upstream ``attuner.prepare --download``. If the Google Drive
  MuSiQue download fails, the official files are taken from their Hugging Face
  mirror at a pinned revision, as upstream's README allows, and checked by SHA-256.
- ``pilot``, ``eval_musique_full``, ``collect``, ``train``, ``eval``,
  ``train_pos``, ``eval_pos``: the upstream commands ``step_commands`` lists.
  ``eval`` first swaps PersonaMem-v2's prepared test file for a fixed random
  1,000-example subset, keeping the original beside it.

Every step appends to local logs and mirrors them, its status, and the per-example
scores of each scored run to --output-dir on a Unity Catalog Volume. Teacher
answers, predictions, and adapters stay on the node and the Volume; none of them
is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

UPSTREAM_COMMIT = "249045b4c91f7b275f61b4fb4c0e6ca5e015578b"
MODEL_ID = "Qwen/Qwen3-4B"
MODEL_REVISION = "1cfa9a7208912126459214e8b04321603b3df60c"
PYTHON_VERSION = "3.11"
UV_VERSION = "0.13.14"
TORCH_REQUIREMENT = "torch==2.8.0"
TENSORFLOW_REQUIREMENT = "tensorflow-cpu==2.20.0"
MUSIQUE_MIRROR = "dgslibisey/MuSiQue"
MUSIQUE_MIRROR_REVISION = "c8f4f8c9465fb69d31a8eae894c3fd509c4ca321"
MUSIQUE_SHA256 = {
    "train": "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a",
    "dev": "15fa63794d18a94ce12411aca6e2327e65b6e83b0b1490efab3f1962e48abf3b",
}
HF_DATASETS = ("WeihangSu/SRA-Bench", "bowen-upenn/PersonaMem-v2")
CONFIG = "configs/qwen3_4b.yaml"
POS_CONFIG = "configs/qwen3_4b_pic_pos.yaml"
MODEL_DIR = "models/Qwen3-4B"
ADAPTER = "checkpoints/Qwen3-4B/attuner/adapter"
POS_ADAPTER = "checkpoints/Qwen3-4B/attuner-pic-pos/adapter"
EVAL_DATASETS = "musique,personamem_v2,theoremqa,champ"
PERSONAMEM_EXAMPLES = 5000
PERSONAMEM_SUBSET_SIZE = 1000
PERSONAMEM_SUBSET_SEED = 260936722
STEPS = ("setup", "prepare", "pilot", "eval_musique_full", "collect", "train", "eval", "train_pos", "eval_pos")


def step_commands(step: str, model: str) -> list[tuple[str, str, list[str]]]:
    """Each step's upstream commands as (label, copy, argv); copy is ``upstream`` or ``pos``."""

    bench = ["-m", "attuner.benchmark", "--model", model, "--gpus", "0"]
    if step == "pilot":
        return [
            ("pilot-musique", "upstream", [*bench, "--config", CONFIG, "--datasets", "musique",
                                           "--methods", "full,pic", "--limit", "500", "--output", "results/pilot"]),
            ("pilot-timing", "upstream", [*bench, "--config", CONFIG, "--datasets", "theoremqa,champ,personamem_v2",
                                          "--methods", "full", "--limit", "50", "--output", "results/pilot-timing"]),
        ]
    if step == "eval_musique_full":
        return [("eval-reference-musique-full", "upstream", [*bench, "--config", CONFIG, "--datasets", "musique",
                                                             "--methods", "full", "--output", "results/quality/Qwen3-4B/reference"])]
    if step == "collect":
        return [("collect", "upstream", [*bench, "--config", CONFIG, "--collect", "--output", "results/teachers/Qwen3-4B"])]
    if step == "train":
        return [("train", "upstream", ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", "-m",
                                       "attuner.train", "--config", CONFIG, "--model", model,
                                       "--output", "checkpoints/Qwen3-4B/attuner"])]
    if step == "eval":
        return [
            ("eval-reference", "upstream", [*bench, "--config", CONFIG, "--datasets", EVAL_DATASETS,
                                            "--methods", "full,pic", "--output", "results/quality/Qwen3-4B/reference"]),
            ("eval-pic-pos", "upstream", [*bench, "--config", CONFIG, "--datasets", "musique",
                                          "--methods", "position_oracle", "--output", "results/quality/Qwen3-4B/reference"]),
            ("eval-attuner", "upstream", [*bench, "--config", CONFIG, "--datasets", EVAL_DATASETS, "--methods",
                                          "pic_attuner", "--adapter", ADAPTER, "--output", "results/quality/Qwen3-4B/attuner"]),
        ]
    if step == "train_pos":
        return [("train-pos", "pos", ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=1", "-m",
                                      "attuner.train", "--config", POS_CONFIG, "--model", model,
                                      "--output", "checkpoints/Qwen3-4B/attuner-pic-pos"])]
    if step == "eval_pos":
        return [("eval-attuner-pic-pos", "pos", [*bench, "--config", POS_CONFIG, "--datasets", "musique,champ",
                                                 "--methods", "pic_pos_attuner", "--adapter", POS_ADAPTER,
                                                 "--output", "results/quality/Qwen3-4B/attuner-pic-pos"])]
    raise ValueError(f"{step} has no upstream commands")


def child_env(base: dict[str, str], local: Path, pos_copy: Path | None = None) -> dict[str, str]:
    """Environment for upstream processes; the ablation copy's code shadows the editable install."""

    env = dict(base)
    if env.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del env["OPENSSL_FORCE_FIPS_MODE"]
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(name, None)
    env.update(
        HF_HOME=str(local / "hf"),
        HF_HUB_DISABLE_TELEMETRY="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONUNBUFFERED="1",
    )
    if pos_copy is not None:
        env["PYTHONPATH"] = f"{pos_copy / 'src'}{os.pathsep}{pos_copy}"
    return env


def personamem_subset_lines(lines: list[str]) -> list[str]:
    """The fixed random PersonaMem-v2 evaluation subset, as the original lines in file order."""

    ids = [str(json.loads(line)["instance_id"]) for line in lines]
    if len(ids) != PERSONAMEM_EXAMPLES or len(set(ids)) != PERSONAMEM_EXAMPLES:
        raise SystemExit(f"PersonaMem-v2 test set has {len(set(ids))} unique ids, not {PERSONAMEM_EXAMPLES}")
    chosen = set(random.Random(PERSONAMEM_SUBSET_SEED).sample(sorted(ids), PERSONAMEM_SUBSET_SIZE))
    return [line for line, instance_id in zip(lines, ids, strict=True) if instance_id in chosen]


def apply_personamem_subset(prepared: Path) -> dict:
    """Swap the prepared PersonaMem-v2 test file for the subset, keeping the original as test.full.jsonl."""

    full, test = prepared / "test.full.jsonl", prepared / "test.jsonl"
    if not full.exists():
        shutil.copyfile(test, full)
    lines = [line for line in full.read_text(encoding="utf-8").splitlines() if line.strip()]
    subset = personamem_subset_lines(lines)
    text = "".join(line + "\n" for line in subset)
    if not test.exists() or test.read_text(encoding="utf-8") != text:
        temporary = test.with_suffix(".tmp")
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(test)
    ids = sorted(str(json.loads(line)["instance_id"]) for line in subset)
    return {"examples": len(subset), "full_sha256": _sha256_file(full), "subset_sha256": _sha256_file(test),
            "ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()}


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
        self.upstream = self.local / "upstream"
        self.pos = self.local / "upstream-pos"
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
              "model_revision": MODEL_REVISION, "python": PYTHON_VERSION}
    if staged.get("sources") != wanted:
        archive = job.local / "upstream.tar"
        shutil.copyfile(args.upstream_archive, archive)
        if _sha256_file(archive) != args.upstream_archive_sha256:
            raise SystemExit("upstream archive SHA-256 differs from the pinned one")
        patch = job.local / "pic_pos_attuner.patch"
        shutil.copyfile(args.patch, patch)
        if _sha256_file(patch) != args.patch_sha256:
            raise SystemExit("ablation patch SHA-256 differs from the pinned one")
        for copy in (job.upstream, job.pos):
            shutil.rmtree(copy, ignore_errors=True)
            copy.mkdir(parents=True)
            with tarfile.open(archive) as tar:
                if tar.pax_headers.get("comment") != UPSTREAM_COMMIT:
                    raise SystemExit("upstream archive is not the pinned commit")
                tar.extractall(copy, filter="data")
        job.require(["git", "apply", "--verbose", str(patch)], log=log, cwd=job.pos)
        for name in ("data", "models"):
            shutil.rmtree(job.pos / name, ignore_errors=True)
            (job.upstream / name).mkdir(exist_ok=True)
            (job.pos / name).symlink_to(job.upstream / name, target_is_directory=True)
        uv_root = job.local / "uv"
        job.require([sys.executable, "-m", "pip", "install", "--target", str(uv_root), f"uv=={UV_VERSION}"], log=log)
        uv = str(uv_root / "bin" / "uv")
        uv_env = {**os.environ, "UV_PYTHON_INSTALL_DIR": str(job.local / "python"), "UV_CACHE_DIR": str(job.local / "uv-cache")}
        shutil.rmtree(job.local / "venv", ignore_errors=True)
        job.require([uv, "python", "install", PYTHON_VERSION], log=log, env=uv_env)
        job.require([uv, "venv", "--python", PYTHON_VERSION, "--seed", str(job.local / "venv")], log=log, env=uv_env)
        env = child_env(os.environ, job.local)
        pip = [str(job.python), "-m", "pip", "install"]
        for install in (["--upgrade", "pip"], [TORCH_REQUIREMENT], ["-e", ".[test]"],
                        ["-e", "third_party/SR-Agents"], [TENSORFLOW_REQUIREMENT]):
            job.require([*pip, *install], log=log, cwd=job.upstream, env=env)
        job.status["pip_check_returncode"] = job.sh([str(job.python), "-m", "pip", "check"], log=log, env=env)
        script = ("import sys\nfrom huggingface_hub import snapshot_download\n"
                  "print(snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3]))\n")
        job.require([str(job.python), "-c", script, MODEL_ID, MODEL_REVISION, str(job.upstream / MODEL_DIR)], log=log, env=env)
        staged["sources"] = wanted
        marker.write_text(json.dumps(staged, indent=1))
    env = child_env(os.environ, job.local)
    (job.out / "env" / "pip-freeze.txt").write_text(job.capture([str(job.python), "-m", "pip", "freeze"], env=env))
    probe = ("import json, sys, torch, transformers\nprint(json.dumps({'python': sys.version.split()[0], 'torch': torch.__version__,"
             " 'torch_cuda': torch.version.cuda, 'cuda_available': torch.cuda.is_available(), 'device': torch.cuda.get_device_name(0)"
             " if torch.cuda.is_available() else None, 'transformers': transformers.__version__}))")
    job.status["torch"] = json.loads(job.capture([str(job.python), "-c", probe], env=env).strip().splitlines()[-1])
    where = "import attuner, baselines; print(attuner.__file__); print(baselines.__file__)"
    job.status["pos_copy_modules"] = job.capture([str(job.python), "-c", where], cwd=job.pos,
                                                  env=child_env(os.environ, job.local, job.pos)).split()
    if not all(path.startswith(str(job.pos)) for path in job.status["pos_copy_modules"]):
        raise SystemExit("the ablation copy does not shadow the editable install")
    if not job.status["torch"]["cuda_available"]:
        raise SystemExit("torch cannot use the GPU")


def prepare(job: Job) -> None:
    log = job.out / "env" / "prepare.log"
    env = child_env(os.environ, job.local)
    revisions = "import json, sys\nfrom huggingface_hub import HfApi\nprint(json.dumps({n: HfApi().dataset_info(n).sha for n in sys.argv[1:]}))"
    job.status["dataset_revisions_before"] = json.loads(job.capture([str(job.python), "-c", revisions, *HF_DATASETS], env=env).strip().splitlines()[-1])
    command = [str(job.python), "-m", "attuner.prepare", "--download"]
    musique_source = "google_drive"
    if job.sh(command, log=log, cwd=job.upstream, env=env):
        raw = job.upstream / "data" / "raw" / "musique"
        if all((raw / f"{split}.jsonl").exists() for split in MUSIQUE_SHA256):
            raise SystemExit("upstream preparation failed after MuSiQue was in place")
        script = ("import shutil, sys\nfrom huggingface_hub import hf_hub_download\n"
                  "for split in ('train', 'dev'):\n"
                  "    path = hf_hub_download(sys.argv[1], f'musique_ans_v1.0_{split}.jsonl', repo_type='dataset', revision=sys.argv[2])\n"
                  "    shutil.copyfile(path, f'{sys.argv[3]}/{split}.jsonl')\n")
        raw.mkdir(parents=True, exist_ok=True)
        job.require([str(job.python), "-c", script, MUSIQUE_MIRROR, MUSIQUE_MIRROR_REVISION, str(raw)], log=log, env=env)
        musique_source = f"huggingface:{MUSIQUE_MIRROR}@{MUSIQUE_MIRROR_REVISION}"
        job.require(command, log=log, cwd=job.upstream, env=env)
    hashes = {str(path.relative_to(job.upstream)): _sha256_file(path)
              for root in ("data/raw", "data/external", "data/prepared") for path in sorted((job.upstream / root).rglob("*"))
              if path.is_file()}
    musique = {split: hashes.get(f"data/raw/musique/{split}.jsonl") for split in MUSIQUE_SHA256}
    job.status.update(musique_source=musique_source, musique_matches_official_sha256=musique == MUSIQUE_SHA256,
                      data_sha256=hashes)
    job.status["dataset_revisions_after"] = json.loads(job.capture([str(job.python), "-c", revisions, *HF_DATASETS], env=env).strip().splitlines()[-1])
    if musique != MUSIQUE_SHA256:
        raise SystemExit(f"MuSiQue files differ from the official SHA-256: {musique}")


def score_rows(evaluation: dict) -> list[dict]:
    """Per-example metrics without any model text."""

    keep = ("instance_id", "correct", "answer_em", "answer_f1", "passed", "score")
    return [{key: row[key] for key in keep if key in row} for row in evaluation["details"]]


def collect_scores(job: Job, label: str, copy: Path, argv: list[str]) -> None:
    output = copy / argv[argv.index("--output") + 1]
    methods = argv[argv.index("--methods") + 1].split(",")
    datasets = argv[argv.index("--datasets") + 1].split(",")
    for method in methods:
        for dataset in datasets:
            run_dir = output / method / dataset
            details = json.loads((run_dir / "official" / "evaluation.json").read_text())
            tokens = {}
            for line in (run_dir / "predictions.jsonl").read_text().splitlines():
                if line.strip():
                    record = json.loads(line)
                    tokens[str(record["instance_id"])] = record.get("output_tokens")
            rows = [{**row, "output_tokens": tokens.get(str(row["instance_id"]))} for row in score_rows(details)]
            (job.out / "scores" / f"{label}--{method}--{dataset}.json").write_text(json.dumps(
                {"run": label, "method": method, "dataset": dataset, "metrics": details.get("metrics"), "rows": rows}, indent=1))


def run_upstream(job: Job, step: str) -> None:
    model = str(job.upstream / MODEL_DIR)
    if step == "eval":
        job.status["personamem_subset"] = apply_personamem_subset(job.upstream / "data" / "prepared" / "personamem_v2")
    for label, copy_name, argv in step_commands(step, model):
        copy = job.upstream if copy_name == "upstream" else job.pos
        env = child_env(os.environ, job.local, job.pos if copy_name == "pos" else None)
        started = time.time()
        job.status["steps"][label] = {"state": "running", "started_at": _now()}
        job.save()
        code = job.sh([str(job.python), *argv], log=job.out / "logs" / f"{label}.log", cwd=copy, env=env)
        job.status["steps"][label] = {"state": "succeeded" if code == 0 else "failed", "returncode": code,
                                      "started_at": job.status["steps"][label]["started_at"], "finished_at": _now(),
                                      "elapsed_s": round(time.time() - started, 1)}
        if code == 0 and "--collect" not in argv and "attuner.train" not in argv:
            collect_scores(job, label, copy, argv)
        job.save()
        if code:
            raise SystemExit(f"{label} failed with {code}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", required=True, help=f"comma-separated, from {', '.join(STEPS)}")
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--upstream-archive", required=True)
    parser.add_argument("--upstream-archive-sha256", required=True)
    parser.add_argument("--patch", required=True)
    parser.add_argument("--patch-sha256", required=True)
    parser.add_argument("--local-root", default="/local_disk0/attuner-repro")
    parser.add_argument("--sync-interval-s", type=float, default=600.0)
    args = parser.parse_args()
    steps = args.steps.split(",")
    if not steps or any(step not in STEPS for step in steps):
        raise SystemExit(f"--steps must name steps from {STEPS}")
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
            elif step == "prepare":
                prepare(job)
            else:
                run_upstream(job, step)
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
