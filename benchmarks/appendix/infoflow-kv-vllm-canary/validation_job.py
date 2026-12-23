"""Run the canary's two engine checks on one Databricks GPU node.

``emulation`` installs Cachet's pinned vLLM environment and the wheel, generates each
method's handoffs for the first examples of each dataset with the release benchmark's
own command, and runs ``engine_validation.py`` on them. ``reference`` builds the InfoFlow
KV reproduction's environment with that folder's ``infoflow_job.py`` (a node that already
holds it is reused) and runs ``upstream_reference.py``. Every input is named by its
SHA-256. Results and logs are written locally and copied to ``--output-dir`` when the
check ends or fails, because Volumes reject appends; model output stays there.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

METHODS = ("infoflow_kv", "cacheblend")
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


def verified(spec: str, local: Path) -> Path:
    """Copy ``PATH=SHA256`` to local disk and check it."""

    source, _, digest = spec.rpartition("=")
    target = local / "inputs" / Path(source).name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if hashlib.sha256(target.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{source} differs from its pinned SHA-256")
    return target


def datasets(specs: list[str], local: Path) -> dict[str, Path]:
    return {name: verified(source, local) for name, _, source in (spec.partition(":") for spec in specs)}


def run(command: list[str], *, env: dict[str, str], log: Path) -> None:
    print(" ".join(command), flush=True)
    with log.open("a", encoding="utf-8") as handle:
        handle.write(f"$ {' '.join(command)}\n")
        handle.flush()
        code = subprocess.run(command, env=env, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode
    if code:
        print(log.read_text(encoding="utf-8")[-6000:], flush=True)
        raise SystemExit(f"command failed with {code}; see {log.name}")


def emulation(args: argparse.Namespace, local: Path, out: Path) -> None:
    wheel, script = verified(args.wheel, local), verified(args.script, local)
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", str(wheel)])
    os.environ["DOCUMENT_KV_PACKAGE_INSTALL_SPEC"] = str(wheel)
    from document_kv_cache import vllm_smoke

    config = vllm_smoke.VLLMSmokeBenchmarkConfig(benchmark_id=args.run_label, output_dir=out, local_root=local.parent)
    vllm_smoke.create_venv(config.venv_dir)
    vllm_smoke.install_vllm(config.venv_python)
    vllm_smoke.install_document_kv_package(config.venv_python, str(wheel))
    versions = vllm_smoke.installed_versions(config.venv_python)
    (out / "environment.json").write_text(json.dumps({"versions": versions, "gpu": vllm_smoke.gpu_hardware_fingerprint()}, indent=1))
    env = {
        **vllm_smoke.server_env(config), "CACHET_TRANSFORMERS_MODEL_ID": MODEL, "CACHET_TRANSFORMERS_MODEL_REVISION": REVISION,
        "CACHET_TRANSFORMERS_TOKENIZER_ID": MODEL, "CACHET_TRANSFORMERS_TOKENIZER_REVISION": REVISION,
        "CACHET_TRANSFORMERS_DEVICE": "cuda", "CACHET_TRANSFORMERS_TORCH_DTYPE": "bfloat16",
    }
    python = str(config.venv_python)
    for dataset, path in datasets(args.dataset, local).items():
        for method in METHODS:
            name, log = f"{dataset}-{method}", out / f"{dataset}-{method}.log"
            work = local / "handoffs" / name
            prepared, manifest = local / f"{name}.jsonl", work / "manifest.json"
            limit = str(args.examples)
            run([python, "-m", "document_kv_cache.dataset_prep", "--dataset", dataset, "--input-jsonl", str(path), "--output-jsonl", str(prepared), "--limit", limit], env=env, log=log)
            run(
                [python, "-m", "document_kv_cache.benchmark_handoff_bundles", "--dataset", dataset, "--input-jsonl", str(prepared),
                 "--output-dir", str(work), "--output-manifest-json", str(manifest), "--backend", "vllm", "--model-id", "qwen3:4b-instruct",
                 "--generator-factory", f"document_kv_cache.selective_recompute:build_{method}_chunk_generator", "--model-revision", REVISION,
                 "--tokenizer-id", MODEL, "--tokenizer-revision", REVISION, "--generator-version", versions["transformers_version_installed"],
                 "--cache-method", method, "--segment-per-document", "--dtype", "bfloat16"],
                env=env, log=log,
            )
            run([python, str(script), "--dataset", dataset, "--method", method, "--input-jsonl", str(prepared), "--handoff-manifest", str(manifest),
                 "--limit", limit, "--output", str(out / f"{name}.json")], env=env, log=log)
            shutil.rmtree(work)


def reference(args: argparse.Namespace, local: Path, out: Path) -> None:
    script, driver_path = verified(args.script, local), verified(args.upstream_driver, local)
    spec = importlib.util.spec_from_file_location("infoflow_job", driver_path)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    sys.modules["infoflow_job"] = driver
    spec.loader.exec_module(driver)
    sys.argv = ["infoflow_job.py", "--steps", "setup", "--run-label", f"{args.run_label}-setup", "--output-dir", f"{args.output_dir}/setup", *json.loads(args.upstream_args_json)]
    driver.main()
    root = Path(driver_root(sys.argv))
    env = driver.child_env(os.environ, root, {"INFOFLOW_NO_SINK": "1", "INFOFLOW_NO_THINK": "1"})
    for dataset, path in datasets(args.dataset, local).items():
        run([str(root / "venv" / "bin" / "python"), str(script), "--upstream-llm-dir", str(root / "upstream-4b" / "llm"),
             "--model-dir", str(root / "models" / "qwen3-4b-instruct-2507"), "--inputs", str(path), "--output", str(out / f"{dataset}.jsonl")],
            env=env, log=out / f"{dataset}.log")


def driver_root(argv: list[str]) -> str:
    return argv[argv.index("--local-root") + 1] if "--local-root" in argv else "/local_disk0/infoflow-repro"


CHECKS = {"emulation": emulation, "reference": reference}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--check", required=True, choices=tuple(CHECKS))
    parser.add_argument("--run-label", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--script", required=True, help="PATH=SHA256 of the check's script")
    parser.add_argument("--dataset", action="append", required=True, help="NAME:PATH=SHA256; repeat per dataset")
    parser.add_argument("--wheel", help="PATH=SHA256 of the Cachet wheel (emulation)")
    parser.add_argument("--examples", type=int, default=20, help="examples per dataset (emulation)")
    parser.add_argument("--upstream-driver", help="PATH=SHA256 of the reproduction's infoflow_job.py (reference)")
    parser.add_argument("--upstream-args-json", default="[]", help="that driver's pinned-input arguments, as a JSON array (reference)")
    parser.add_argument("--local-root", default="/local_disk0/selective-recompute")
    args = parser.parse_args()
    # Databricks Runtime 18 sets this, and OpenCV's bundled OpenSSL then aborts.
    if os.environ.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del os.environ["OPENSSL_FORCE_FIPS_MODE"]
    local = Path(args.local_root) / args.run_label
    out = local / "out"
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()
    try:
        CHECKS[args.check](args, local, out)
        (out / "complete.json").write_text(json.dumps({"check": args.check, "elapsed_s": round(time.time() - started, 1)}) + "\n")
    finally:
        shutil.copytree(out, args.output_dir, dirs_exist_ok=True)
    shutil.rmtree(local)
    return 0


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
