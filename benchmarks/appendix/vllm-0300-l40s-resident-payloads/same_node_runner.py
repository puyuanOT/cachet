"""Run Cachet's vLLM release benchmark more than once on one Databricks node.

Usage, as a Databricks ``spark_python_task``:

    same_node_runner.py --runner PATH [--remove-local-dir-after-each-pass] --pass-json JSON [--pass-json JSON ...]

``--runner`` is the release benchmark's own runner script
(``document_kv_cache.databricks_vllm_smoke_job.VLLM_SMOKE_RUNNER_SCRIPT``), and
each ``--pass-json`` is the argument list that runner takes for one pass, as a
JSON array of strings. The passes run in the order given, each in its own
process, so every pass loads from the same node's disk; the first pass that
fails stops the run. Like the release runner, it raises ``SystemExit`` only on
failure: Databricks runs the script under IPython, which reports even
``SystemExit(0)`` as a failed task.

With ``--remove-local-dir-after-each-pass``, each pass's local working directory,
``<--local-root>/cachet-vllm-smoke-<--benchmark-id>`` (its prepared inputs,
handoffs, and vLLM environment), is deleted as soon as the pass succeeds, the
last pass included, so jobs that run one after another on a long-lived cluster
do not fill its local disk. A pass has already copied its records, telemetry,
and server logs to its output directory; its handoffs are not kept.

Passes run without ``OPENSSL_FORCE_FIPS_MODE`` when it is ``0``. Databricks
Runtime 18 sets it so, but the Red Hat-patched OpenSSL 1.1.1k that
opencv-python-headless bundles in the vLLM environment forces FIPS mode whenever
the variable exists and then aborts on its failed self-test.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_LOCAL_ROOT = "/local_disk0"


def cluster_file_path(path: str) -> str:
    if path.startswith("dbfs:/"):
        return "/dbfs/" + path.removeprefix("dbfs:/").lstrip("/")
    return path


def pass_arguments(passes: Sequence[str]) -> list[list[str]]:
    """Each pass's runner arguments, in order."""

    arguments = []
    for raw in passes:
        argv = json.loads(raw)
        if not isinstance(argv, list) or not argv or not all(isinstance(item, str) for item in argv):
            raise ValueError("each --pass-json must be a non-empty JSON array of strings")
        arguments.append(argv)
    return arguments


def pass_commands(runner: str, passes: Sequence[str]) -> list[list[str]]:
    """The command each pass runs, in order."""

    return [[sys.executable, cluster_file_path(runner), *argv] for argv in pass_arguments(passes)]


def pass_local_dir(argv: Sequence[str]) -> Path:
    """The local working directory the release runner creates for one pass's arguments."""

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--benchmark-id")
    parser.add_argument("--local-root", default=DEFAULT_LOCAL_ROOT)
    args, _ = parser.parse_known_args(list(argv))
    benchmark_id = args.benchmark_id
    if not benchmark_id or "/" in benchmark_id or benchmark_id in {".", ".."}:
        raise ValueError(f"each pass must name a plain --benchmark-id, got {benchmark_id!r}")
    return Path(args.local_root) / f"cachet-vllm-smoke-{benchmark_id}"


def remove_local_dir(path: Path) -> None:
    shutil.rmtree(path)
    free_gb = shutil.disk_usage(path.parent).free / 1e9
    print(f"same_node_runner: removed {path}; {free_gb:.1f} GB free on {path.parent}", flush=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--pass-json", action="append", required=True)
    parser.add_argument("--remove-local-dir-after-each-pass", action="store_true")
    args = parser.parse_args(argv)
    commands = pass_commands(args.runner, args.pass_json)
    local_dirs = (
        [pass_local_dir(argv) for argv in pass_arguments(args.pass_json)]
        if args.remove_local_dir_after_each_pass
        else []
    )
    if os.environ.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del os.environ["OPENSSL_FORCE_FIPS_MODE"]
    for index, command in enumerate(commands):
        subprocess.run(command, check=True)
        if local_dirs:
            remove_local_dir(local_dirs[index])
    return 0


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
