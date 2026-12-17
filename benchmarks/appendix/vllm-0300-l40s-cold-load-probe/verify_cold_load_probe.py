"""Recompute the L40S cold-load probe's summary and its pre-registered reading.

Usage:

    python benchmarks/appendix/vllm-0300-l40s-cold-load-probe/verify_cold_load_probe.py

Checks the record's self-digest; that it holds every pre-registered condition
with its full count of jobs and disk reads, each job loading every chunk of
every payload; and that its summary and interpretation are the ones the probe's
own ``summarize`` derives from its jobs and reads. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECORD = HERE / "cold-load-probe.json"
PROBE = HERE / "cold_load_probe.py"


def probe() -> Any:
    spec = importlib.util.spec_from_file_location("l40s_cold_load_probe", PROBE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    body = dict(record)
    body["closed_record_sha256"] = ""
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


def verify(record: Mapping[str, Any]) -> list[str]:
    module = probe()
    issues = []
    if record.get("record_type") != module.RECORD_TYPE:
        issues.append(f"record_type must be {module.RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if record.get("probe_sha256") != hashlib.sha256(PROBE.read_bytes()).hexdigest():
        issues.append("probe_sha256 does not match cold_load_probe.py")
    layout = record["layout"]
    chunks = layout["num_layers"] * -(-layout["total_tokens"] // layout["layer_chunk_tokens"])
    payload_bytes = layout["total_tokens"] * layout["bytes_per_token"]
    jobs = record["loader"]
    counts = Counter((job["readers"], len(job["files"]), job["cache"]) for job in jobs)
    expected = {
        (readers, items, cache): module.LOADER_REPEATS
        for readers in module.READERS
        for items, cache in module.CONDITIONS
    }
    if dict(counts) != expected:
        issues.append("loader jobs must be every pre-registered condition, repeated in full")
    for job in jobs:
        if len(set(job["files"])) != len(job["files"]) or any(
            item["chunks"] != chunks or item["bytes"] != payload_bytes for item in job["items"]
        ):
            issues.append(f"readers {job['readers']} {job['cache']} repeat {job['repeat']} did not load every chunk of distinct payloads")
            break
    disk = record["disk"]
    if dict(Counter((run["threads"], run["files"]) for run in disk)) != {
        (threads, files): module.RAW_REPEATS for threads in module.RAW_THREADS for files in (1, 3)
    }:
        issues.append("disk reads must be every pre-registered condition, repeated in full")
    if any(run["bytes"] != run["files"] * payload_bytes for run in disk):
        issues.append("a disk read did not cover its files")
    if issues:
        return issues
    if canonical(module.summarize(disk, jobs)) != canonical(record["summary"]):
        issues.append("summary differs from the values derived from the record")
    return issues


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, default=RECORD)
    args = parser.parse_args(argv)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    issues = verify(record)
    for issue in issues:
        print(f"FAIL: {issue}")
    if not issues:
        print(f"OK: {record['closed_record_sha256']}")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
