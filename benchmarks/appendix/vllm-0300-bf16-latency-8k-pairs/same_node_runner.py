"""Run Cachet's vLLM release benchmark more than once on one Databricks node.

Usage, as a Databricks ``spark_python_task``:

    same_node_runner.py --runner PATH --pass-json JSON [--pass-json JSON ...]

``--runner`` is the release benchmark's own runner script
(``document_kv_cache.databricks_vllm_smoke_job.VLLM_SMOKE_RUNNER_SCRIPT``), and
each ``--pass-json`` is the argument list that runner takes for one pass, as a
JSON array of strings. The passes run in the order given, each in its own
process, so every pass loads from the same node's disk; the first pass that
fails stops the run. Like the release runner, it raises ``SystemExit`` only on
failure: Databricks runs the script under IPython, which reports even
``SystemExit(0)`` as a failed task.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections.abc import Sequence


def cluster_file_path(path: str) -> str:
    if path.startswith("dbfs:/"):
        return "/dbfs/" + path.removeprefix("dbfs:/").lstrip("/")
    return path


def pass_commands(runner: str, passes: Sequence[str]) -> list[list[str]]:
    """The command each pass runs, in order."""

    commands = []
    for raw in passes:
        argv = json.loads(raw)
        if not isinstance(argv, list) or not argv or not all(isinstance(item, str) for item in argv):
            raise ValueError("each --pass-json must be a non-empty JSON array of strings")
        commands.append([sys.executable, cluster_file_path(runner), *argv])
    return commands


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", required=True)
    parser.add_argument("--pass-json", action="append", required=True)
    args = parser.parse_args(argv)
    for command in pass_commands(args.runner, args.pass_json):
        subprocess.run(command, check=True)
    return 0


if __name__ == "__main__":
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
