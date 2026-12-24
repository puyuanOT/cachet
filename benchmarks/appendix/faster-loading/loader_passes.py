"""Run a list of release-benchmark passes on one node, from a pinned file.

    loader_passes.py --same-node-runner PATH=SHA256 --runner PATH --passes PATH=SHA256 --stop-file PATH

``--passes`` is a JSON array with one argument list per pass. Databricks limits a task's
parameters to 10,000 bytes, which eight passes exceed. The passes run through the
resident-payload study's ``same_node_runner.py``, which deletes each pass's local files when
it succeeds. A failed pass writes ``--stop-file``, which keeps later attempts from starting.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path


def pinned(spec: str) -> Path:
    path, _, digest = spec.rpartition("=")
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise SystemExit(f"{path} differs from its pinned SHA-256")
    return Path(path)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--same-node-runner", required=True)
    parser.add_argument("--runner", required=True)
    parser.add_argument("--passes", required=True)
    parser.add_argument("--stop-file", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.stop_file.exists():
        raise SystemExit(f"not started: {args.stop_file.read_text(encoding='utf-8').strip()}")
    spec = importlib.util.spec_from_file_location("same_node_runner", pinned(args.same_node_runner))
    assert spec is not None and spec.loader is not None
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    passes = json.loads(pinned(args.passes).read_text(encoding="utf-8"))
    try:
        code = runner.main(["--runner", args.runner, "--remove-local-dir-after-each-pass", *(item for one in passes for item in ("--pass-json", json.dumps(one)))])
        if code:
            raise SystemExit(f"a pass failed with {code}")
    except BaseException as error:
        args.stop_file.parent.mkdir(parents=True, exist_ok=True)
        args.stop_file.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
        raise
    return 0


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
