"""Run one comparison job on a Databricks node, unless the campaign has stopped.

    comparison_runner.py --runner PATH --stop-file PATH --pass-json JSON

``--runner`` is the release benchmark's own runner script
(``document_kv_cache.databricks_vllm_smoke_job.VLLM_SMOKE_RUNNER_SCRIPT``) and
``--pass-json`` its arguments, as a JSON array of strings. Jobs are chained in Databricks,
so nothing outside the workspace can stop the next one. Instead, a job that fails writes
its name and time to the shared ``--stop-file``, and every job checks for that file before
it starts. A job whose node never came up runs none of this, so losing capacity does not
stop the campaign. The job's local working directory is deleted when it ends, so jobs that
follow each other on a long-lived node do not fill its disk.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path


def job_identity(argv: Sequence[str]) -> tuple[str, Path]:
    """The job's benchmark id and the local working directory the release runner creates for it."""

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--benchmark-id", required=True)
    parser.add_argument("--local-root", default="/local_disk0")
    known, _ = parser.parse_known_args(list(argv))
    if "/" in known.benchmark_id or known.benchmark_id in {".", ".."}:
        raise ValueError(f"the job must name a plain --benchmark-id, got {known.benchmark_id!r}")
    return known.benchmark_id, Path(known.local_root) / f"cachet-vllm-smoke-{known.benchmark_id}"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--stop-file", required=True, type=Path)
    parser.add_argument("--pass-json", required=True)
    args = parser.parse_args(argv)
    job_argv = json.loads(args.pass_json)
    if not isinstance(job_argv, list) or not all(isinstance(item, str) for item in job_argv):
        raise ValueError("--pass-json must be a JSON array of strings")
    name, local_dir = job_identity(job_argv)
    if args.stop_file.exists():
        raise SystemExit(f"{name} not started: the campaign stopped: {args.stop_file.read_text(encoding='utf-8').strip()}")
    # Databricks Runtime 18 sets this, and OpenCV's bundled OpenSSL then aborts.
    if os.environ.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del os.environ["OPENSSL_FORCE_FIPS_MODE"]
    try:
        code = subprocess.run([sys.executable, args.runner, *job_argv], check=False).returncode
        if code:
            args.stop_file.parent.mkdir(parents=True, exist_ok=True)
            args.stop_file.write_text(f"{name} failed with {code} at {datetime.now(timezone.utc).isoformat()}\n", encoding="utf-8")
            raise SystemExit(f"{name} failed with {code}")
    finally:
        shutil.rmtree(local_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
