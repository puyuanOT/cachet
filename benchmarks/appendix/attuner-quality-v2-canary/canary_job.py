"""Databricks job: teacher answers, Attuner adapters, and the Transformers canary for Qwen3-4B-Instruct-2507.

Runs named steps on the dedicated single-GPU node, in the virtualenv the Attuner
reproduction built there (torch 2.8.0, transformers 4.57.1):

- ``setup``: copy the inputs from the Volume and verify them against their
  manifest, verify the harness by SHA-256, and snapshot the pinned model.
- ``teachers``: greedy full-prefill answers for the HotpotQA and MuSiQue training sets.
- ``train``: the HotpotQA, MuSiQue, and mixed adapters.
- ``canary``: every arm the plan lists on the canary examples.

Outputs (teacher token ids, adapters, logs, and canary answers as token ids) are
mirrored to --output-dir on the Volume and never committed.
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
import traceback
from datetime import datetime, timezone
from pathlib import Path

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
VENV_PYTHON = "/local_disk0/attuner-repro/venv/bin/python"
TRAINING_SETS = ("train-hotpotqa", "train-musique")
ADAPTERS = {"hotpotqa": "train-hotpotqa", "musique": "train-musique", "mixed": "train-hotpotqa,train-musique"}
# (canary input, arm, adapter): NIAH and Biography have one Vanilla segment per example, so they get no adapter.
CANARY_RUNS = (
    *((name, arm, None) for name in ("canary-hotpotqa", "canary-musique", "canary-niah", "canary-biography") for arm in ("full", "vanilla")),
    ("canary-hotpotqa", "attuner", "hotpotqa"),
    ("canary-musique", "attuner", "musique"),
    ("canary-hotpotqa", "attuner", "mixed"),
    ("canary-musique", "attuner", "mixed"),
)
STEPS = ("setup", "teachers_pilot", "teachers", "train", "canary")
TEACHER_PILOT_EXAMPLES = 100


def step_commands(step: str, *, harness: str, model: str, data: str, out: str) -> list[tuple[str, list[str]]]:
    base = [harness]
    if step in ("teachers_pilot", "teachers"):
        limit = ["--limit", str(TEACHER_PILOT_EXAMPLES)] if step == "teachers_pilot" else []
        return [(f"{step.replace('_', '-')}-{name}", [*base, "teachers", "--model-dir", model, "--data-dir", data, "--datasets", name,
                                                       "--output", f"{out}/teachers/{name}.jsonl", *limit]) for name in TRAINING_SETS]
    if step == "train":
        return [(f"train-{adapter}", [*base, "train", "--model-dir", model, "--data-dir", data, "--datasets", names,
                                      "--teacher-dir", f"{out}/teachers", "--output", f"{out}/adapters/{adapter}"])
                for adapter, names in ADAPTERS.items()]
    if step == "canary":
        runs = []
        for name, arm, adapter in CANARY_RUNS:
            label = f"{name}-{arm}" + (f"-{adapter}" if adapter else "")
            argv = [*base, "generate", "--model-dir", model, "--data-dir", data, "--datasets", name, "--arm", arm,
                    "--output", f"{out}/canary/{label}.jsonl"]
            if adapter:
                argv += ["--adapter", f"{out}/adapters/{adapter}"]
            runs.append((label, argv))
        return runs
    raise ValueError(f"{step} has no harness commands")


def child_env(base: dict[str, str], local: Path) -> dict[str, str]:
    env = dict(base)
    if env.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del env["OPENSSL_FORCE_FIPS_MODE"]
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(name, None)
    env.update(HF_HOME=str(local / "hf"), HF_HUB_DISABLE_TELEMETRY="1", TOKENIZERS_PARALLELISM="false", PYTHONUNBUFFERED="1")
    return env


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", required=True)
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--inputs-dir", required=True, help="Volume directory with the built inputs and manifest.json")
    parser.add_argument("--harness", required=True)
    parser.add_argument("--harness-sha256", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--local-root", default="/local_disk0/attuner-1b")
    args = parser.parse_args()
    steps = args.steps.split(",")
    if any(step not in STEPS for step in steps):
        raise SystemExit(f"--steps must name steps from {STEPS}")
    local = Path(args.local_root)
    data, out, logs = local / "data", local / "out", local / "logs" / args.run_label
    for path in (data, out, logs):
        path.mkdir(parents=True, exist_ok=True)
    volume = Path(args.output_dir)
    status: dict = {"started_at": _now(), "argv": sys.argv[1:], "steps": {}}

    def save(**updates: object) -> None:
        status.update(updates, updated_at=_now())
        (logs / "status.json").write_text(json.dumps(status, indent=1, sort_keys=True))
        for source, target in ((logs, volume / "runs" / args.run_label), (out, volume / "out")):
            try:
                shutil.copytree(source, target, dirs_exist_ok=True)
            except OSError as error:
                print(f"sync {source} failed: {error}", flush=True)

    harness = local / "attuner_cachet.py"
    model = local / "models" / "Qwen3-4B-Instruct-2507"
    env = child_env(os.environ, local)
    try:
        for step in steps:
            save(phase=step)
            if step == "setup":
                shutil.copyfile(args.harness, harness)
                if _sha256(harness) != args.harness_sha256:
                    raise SystemExit("harness SHA-256 differs from the pinned one")
                manifest = json.loads(Path(args.inputs_dir, "manifest.json").read_text())
                for group in ("train", "canary"):
                    for name, entry in manifest[group].items():
                        stem = f"{group}-{name}"
                        for suffix, key in ((".tokens.npz", "tokens_sha256"), (".jsonl", "jsonl_sha256")):
                            target = data / f"{stem}{suffix}"
                            shutil.copyfile(Path(args.inputs_dir, f"{stem}{suffix}"), target)
                            if _sha256(target) != entry[key]:
                                raise SystemExit(f"{target.name} differs from its manifest")
                        shutil.copyfile(Path(args.inputs_dir, f"{stem}.ids.json"), data / f"{stem}.ids.json")
                script = ("import sys\nfrom huggingface_hub import snapshot_download\n"
                          "print(snapshot_download(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3]))\n")
                subprocess.run([VENV_PYTHON, "-c", script, MODEL_ID, MODEL_REVISION, str(model)], check=True, env=env)
                probe = "import json, torch, transformers; print(json.dumps({'torch': torch.__version__, 'transformers': transformers.__version__, 'device': torch.cuda.get_device_name(0)}))"
                status["environment"] = json.loads(subprocess.run([VENV_PYTHON, "-c", probe], check=True, env=env, capture_output=True, text=True).stdout.strip().splitlines()[-1])
                continue
            for label, argv in step_commands(step, harness=str(harness), model=str(model), data=str(data), out=str(out)):
                started = time.time()
                status["steps"][label] = {"state": "running", "started_at": _now()}
                save()
                with (logs / f"{label}.log").open("a", encoding="utf-8") as handle:
                    code = subprocess.run([VENV_PYTHON, *argv], stdout=handle, stderr=subprocess.STDOUT, env=env, check=False).returncode
                status["steps"][label].update(state="succeeded" if code == 0 else "failed", returncode=code, finished_at=_now(),
                                              elapsed_s=round(time.time() - started, 1))
                save()
                if code:
                    raise SystemExit(f"{label} failed with {code}")
        save(phase="complete", finished_at=_now())
        return 0
    except BaseException as error:
        save(phase="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc(), finished_at=_now())
        raise


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
