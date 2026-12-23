"""Databricks job: retrain Attuner on Qwen3-4B with the authors' code, keeping every costly output.

The Phase 1A driver (``attuner-upstream-reproduction/attuner_job.py``, passed as
``--base-driver`` and checked by SHA-256) supplies the environment, the data, and the
upstream commands. Its runs left the teacher answers and adapters on the node's local
disk, and they were lost with the node. This job differs in three ways:

- Teacher collection is split across nodes with upstream's own ``--shard`` option, and
  upstream's own collector merges the parts. Each part is copied to ``--keep-dir`` on the
  Volume as it grows, and a restarted job continues from the last copy.
- ``keep`` copies a finished output to the Volume, reads it back, and fails the job unless
  the SHA-256 matches. A job succeeds only after all its outputs are kept.
- The prepared data must equal Phase 1A's, file by file.

A job that fails for its own reasons writes ``STOP`` beside its status, and later attempts
refuse to start until it is removed. An attempt whose node is lost writes nothing, so its
retry resumes.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import shutil
import sys
import threading
import time
import traceback
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

SOURCES = {"musique": 4000, "bigcodebench": 4000, "personamem_v2": 4000}
TEACHERS = "results/teachers/Qwen3-4B"
MERGED_TEACHERS = "data/teachers/Qwen3-4B"
STEPS = ("collect_shard", "train_local", "train_true")
# Each trained adapter: the base driver's training and evaluation steps, and where they write.
ADAPTERS = {
    "train_local": {"name": "local-positions", "copy": "upstream", "train": "train", "checkpoint": "checkpoints/Qwen3-4B/attuner"},
    "train_true": {"name": "true-positions", "copy": "pos", "train": "train_pos", "checkpoint": "checkpoints/Qwen3-4B/attuner-pic-pos"},
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_base(path: Path, expected_sha256: str) -> ModuleType:
    if sha256_file(path) != expected_sha256:
        raise SystemExit("the base driver differs from its pinned SHA-256")
    spec = importlib.util.spec_from_file_location("attuner_job", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def keep(local: Path, kept: Path) -> dict[str, Any]:
    """Copy one finished file to the Volume and prove that the copy is whole."""

    expected = sha256_file(local)
    kept.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(local, kept)
    if sha256_file(kept) != expected:
        raise SystemExit(f"{kept} does not match {local} after copying")
    return {"path": kept.name, "bytes": local.stat().st_size, "sha256": expected}


def restore(kept: Path, local: Path, expected_sha256: str) -> None:
    local.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(kept, local)
    if sha256_file(local) != expected_sha256:
        raise SystemExit(f"{kept} differs from the SHA-256 its manifest records")


def shard_size(total: int, shard: int, shards: int) -> int:
    """Rows upstream gives one shard: ``rows[shard::shards]``."""

    return len(range(shard, total, shards))


def check_prepared_data(actual: dict[str, str], expected: dict[str, str]) -> None:
    differing = sorted(name for name, digest in expected.items() if actual.get(name) != digest)
    if differing:
        raise SystemExit(f"prepared data differs from Phase 1A's: {differing}")


def collect_command(dataset: str, model: str, config: str, shard: int, shards: int) -> list[str]:
    """Upstream's own collection worker for one shard of one training source."""

    return ["-m", "attuner.benchmark", "--worker", "--collect", "--config", config, "--model", model, "--datasets", dataset,
            "--methods", "full", "--output", TEACHERS, "--shard", str(shard), "--shards", str(shards)]


def merge_command(model: str, config: str, shards: int) -> list[str]:
    """Upstream's collector over finished parts: its workers find nothing pending, and it merges them."""

    return ["-m", "attuner.benchmark", "--model", model, "--gpus", ",".join(map(str, range(shards))), "--config", config,
            "--collect", "--output", TEACHERS]


def evaluation_command(step: str, base: ModuleType, model: str) -> tuple[str, list[str]]:
    """MuSiQue with the new adapter, by upstream's evaluator."""

    adapter = ADAPTERS[step]
    config, method = (base.CONFIG, "pic_attuner") if step == "train_local" else (base.POS_CONFIG, "pic_pos_attuner")
    output = f"results/quality/Qwen3-4B/{adapter['name']}"
    return output, ["-m", "attuner.benchmark", "--model", model, "--gpus", "0", "--config", config, "--datasets", "musique",
                    "--methods", method, "--adapter", f"{adapter['checkpoint']}/adapter", "--output", output]


class PartMirror(threading.Thread):
    """Copies each growing part to the Volume, whole, so a replacement node can resume it."""

    def __init__(self, pairs: Sequence[tuple[Path, Path]], interval_s: float) -> None:
        super().__init__(daemon=True)
        self.pairs, self.interval_s, self.done = tuple(pairs), interval_s, threading.Event()

    def copy(self) -> None:
        for local, kept in self.pairs:
            if local.exists():
                kept.parent.mkdir(parents=True, exist_ok=True)
                # If the node dies mid-copy the last line is cut, and upstream drops a cut last line on resume.
                shutil.copyfile(local, kept)

    def run(self) -> None:
        while not self.done.wait(self.interval_s):
            try:
                self.copy()
            except OSError as error:
                print(f"mirroring failed, will retry: {error}", flush=True)


def run(job: Any, base: ModuleType, label: str, argv: list[str], *, patched: bool = False) -> None:
    """Run one upstream command, recording its state and time like the base driver does."""

    copy = job.pos if patched else job.upstream
    env = base.child_env(base.os.environ, job.local, job.pos if patched else None)
    started = time.time()
    job.status["steps"][label] = {"state": "running"}
    job.save()
    code = job.sh([str(job.python), *argv], log=job.out / "logs" / f"{label}.log", cwd=copy, env=env)
    job.status["steps"][label] = {"state": "failed" if code else "succeeded", "returncode": code, "elapsed_s": round(time.time() - started, 1)}
    job.save()
    if code:
        raise SystemExit(f"{label} failed with {code}")


def collect_shard(job: Any, base: ModuleType, args: argparse.Namespace) -> None:
    model = str(job.upstream / base.MODEL_DIR)
    parts = {name: job.upstream / TEACHERS / name / "parts" / f"{args.shard}.jsonl" for name in SOURCES}
    kept = {name: Path(args.keep_dir) / "teachers" / "parts" / name / f"{args.shard}.jsonl" for name in SOURCES}
    for name, part in parts.items():
        if kept[name].exists() and not part.exists():
            part.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(kept[name], part)
    mirror = PartMirror([(parts[name], kept[name]) for name in SOURCES], args.mirror_interval_s)
    mirror.start()
    try:
        for name in SOURCES:
            run(job, base, f"collect-{name}-{args.shard}", collect_command(name, model, base.CONFIG, args.shard, args.shards))
    finally:
        mirror.done.set()
        mirror.join()
        mirror.copy()
    files = {}
    for name, total in SOURCES.items():
        rows = [line for line in parts[name].read_text(encoding="utf-8").splitlines() if line.strip()]
        if len(rows) != shard_size(total, args.shard, args.shards):
            raise SystemExit(f"{name} shard {args.shard} holds {len(rows)} answers")
        files[name] = {**keep(parts[name], kept[name]), "answers": len(rows)}
    write_manifest(Path(args.keep_dir) / "teachers" / f"shard-{args.shard}-of-{args.shards}.json", {"shard": args.shard, "shards": args.shards, "files": files})
    job.status["kept"] = files


def write_manifest(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(value, indent=1, sort_keys=True) + "\n"
    path.write_text(text, encoding="utf-8")
    if path.read_text(encoding="utf-8") != text:
        raise SystemExit(f"{path} was not written whole")


def merge_teachers(job: Any, base: ModuleType, args: argparse.Namespace) -> dict[str, Any]:
    """Restore every shard's parts, check them against their manifests, and let upstream merge them."""

    root = Path(args.keep_dir) / "teachers"
    for shard in range(args.shards):
        manifest = json.loads((root / f"shard-{shard}-of-{args.shards}.json").read_text(encoding="utf-8"))
        for name in SOURCES:
            restore(root / "parts" / name / f"{shard}.jsonl", job.upstream / TEACHERS / name / "parts" / f"{shard}.jsonl", manifest["files"][name]["sha256"])
    run(job, base, "merge-teachers", merge_command(str(job.upstream / base.MODEL_DIR), base.CONFIG, args.shards))
    merged = {}
    for name, total in SOURCES.items():
        path = job.upstream / MERGED_TEACHERS / f"{name}.jsonl"
        answers = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        if answers != total:
            raise SystemExit(f"merged {name} teachers hold {answers} answers, not {total}")
        merged[name] = {**keep(path, root / "merged" / f"{name}.jsonl"), "answers": answers}
    return merged


def train_and_evaluate(job: Any, base: ModuleType, args: argparse.Namespace, step: str) -> None:
    adapter, model = ADAPTERS[step], str(job.upstream / base.MODEL_DIR)
    patched = adapter["copy"] == "pos"
    copy, kept = (job.pos if patched else job.upstream), Path(args.keep_dir) / "adapters" / adapter["name"]
    job.status["teachers"] = merge_teachers(job, base, args)
    ((label, _, argv),) = base.step_commands(adapter["train"], model)
    run(job, base, label, argv, patched=patched)
    checkpoint = copy / adapter["checkpoint"]
    # Kept before the evaluation, so nothing after training can lose the adapter.
    outputs = ("adapter/adapter.pt", "adapter/adapter_config.json", "summary.json", "run_manifest.json")
    files = {name: keep(checkpoint / name, kept / name) for name in outputs}
    write_manifest(kept / "manifest.json", {"adapter": adapter["name"], "files": files, "teachers": job.status["teachers"]})
    output, command = evaluation_command(step, base, model)
    label = f"eval-{adapter['name']}"
    run(job, base, label, command, patched=patched)
    base.collect_scores(job, label, copy, command)
    method = command[command.index("--methods") + 1]
    files["predictions.jsonl"] = keep(copy / output / method / "musique" / "predictions.jsonl", kept / "musique-predictions.jsonl")
    job.status["kept"] = files


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--step", required=True, choices=STEPS)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True, help="Volume directory for this job's status, logs, and scores")
    parser.add_argument("--keep-dir", required=True, help="Volume directory for teacher answers, adapters, and predictions")
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--base-driver", required=True, type=Path)
    for name in ("upstream-archive", "patch"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--shard", type=int, default=0)
    # The merged file must not depend on how collection was split, but upstream's part names do.
    parser.add_argument("--shards", type=int, required=True)
    parser.add_argument("--local-root", default="/local_disk0/attuner-repro")
    parser.add_argument("--mirror-interval-s", type=float, default=600.0)
    args = parser.parse_args(argv)
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be below --shards")
    plan = json.loads(args.plan.read_text(encoding="utf-8"))["attuner"]
    stop = Path(args.output_dir) / "STOP"
    if stop.exists():
        raise SystemExit(f"{args.run_label} not started: {stop.read_text(encoding='utf-8').strip()}")
    base = load_base(args.base_driver, plan["base_driver_sha256"])
    base_args = argparse.Namespace(
        local_root=args.local_root, run_label=args.run_label, output_dir=args.output_dir, upstream_archive=args.upstream_archive,
        upstream_archive_sha256=plan["upstream_archive_sha256"], patch=args.patch, patch_sha256=plan["patch_sha256"],
    )
    job = base.Job(base_args)
    try:
        job.save(phase="setup")
        base.setup(job)
        job.save(phase="prepare")
        base.prepare(job)
        check_prepared_data(job.status["data_sha256"], plan["prepared_data_sha256"])
        job.save(phase=args.step)
        if args.step == "collect_shard":
            collect_shard(job, base, args)
        else:
            train_and_evaluate(job, base, args, args.step)
        job.save(phase="complete")
    except BaseException as error:
        job.save(phase="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        stop.write_text(f"{args.run_label} failed: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
    return 0


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
