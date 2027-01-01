"""Benchmark plan execution helpers for Document KV Cache."""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeAlias

from document_kv_cache.benchmarks import SUPPORTED_V1_DATASETS
from document_kv_cache.storage import local_path


BENCHMARK_PLAN_EXECUTION_RECORD_TYPE = "document_kv.benchmark_plan_execution.v1"
BENCHMARK_PLAN_SOURCE_RECORD_TYPE = "document_kv.benchmark_plan_source.v1"
_PRELOADED_PLAN_PAYLOAD: ContextVar[tuple[str, bytes] | None] = ContextVar(
    "_PRELOADED_PLAN_PAYLOAD",
    default=None,
)
_BENCHMARK_JOB_PLAN_KEYS = frozenset(
    {
        "plan_version",
        "suite_id",
        "model_id",
        "hardware_target",
        "require_all_v1_datasets",
        "datasets",
        "commands",
        "benchmark_output_json",
        "evidence_gate_output_json",
        "evidence_policy",
        "artifact_identity_jsons",
        "cache_state_attestation_jsons",
        "benchmark_arm_specs_json",
        "benchmark_arm_spec_json_files",
        "experiment",
        "storage_benchmark_output_json",
        "release_evidence_output_json",
        "release_storage_benchmark_json",
        "release_engine_probe_jsons",
        "release_engine_actions_jsons",
        "release_bundle_output_dir",
        "release_bundle_output_json",
        "release_bundle",
        "engine_launch_config_output_dir",
        "engine_launch_config_sglang_provider_factory",
        "github_governance_output_json",
        "repository_hygiene_output_json",
        "native_probe_factories_output_json",
        "release_preflight_output_json",
        "benchmark_handoff_generator_factory",
        "benchmark_handoff_output_dir",
        "benchmark_handoff_dtype",
        "benchmark_handoff_backend",
        "benchmark_handoff_sglang_hicache_page_size",
        "benchmark_handoff_cache_method",
        "benchmark_handoff_segment_per_document",
        "benchmark_handoff_payload_chunk_checksums",
        "benchmark_handoff_payload_chunk_digest",
        "benchmark_handoff_cold_load_sidecars",
        "benchmark_handoff_generator_version",
        "isolated_arm_jobs",
        "planned_engine_probes",
        "notes",
    }
)
_BENCHMARK_JOB_PLAN_COMMAND_KEYS = frozenset({"name", "argv", "shell"})
_BENCHMARK_JOB_PLAN_EXPERIMENT_KEYS = frozenset(
    {
        "measurement_scopes",
        "repeats",
        "request_parallelism",
        "warmups",
        "evict_page_cache_before_requests",
        "warm_page_cache_before_requests",
        "shuffle",
        "benchmark_seed",
        "generation_seed",
        "interleave_examples",
        "isolate_arms",
        "prefix_cache_salt_mode",
        "model_revision",
        "canonical_model_id",
        "tokenizer_id",
        "tokenizer_revision",
        "lora_id",
        "engine_id",
        "engine_version",
        "serving_platform",
        "model_dtype",
        "model_quantization",
        "runtime_kv_dtype",
        "layout_version",
        "payload_axis_order",
        "block_size",
        "key_position_encoding",
        "rope_theta",
        "rope_rotary_dim",
        "tensor_parallel_size",
        "pipeline_parallel_size",
        "package_revisions",
        "prompt_template_version",
        "input_tokens_target",
        "max_output_tokens",
        "hardware_fingerprint",
        "runtime_id",
        "runtime_version",
        "storage_identity",
        "cache_state",
        "complete_dataset_split",
        "comparison_mode",
        "varied_setting",
        "reference_arm_id",
    }
)
BenchmarkCommandContext: TypeAlias = Callable[[str], AbstractContextManager[object]]
_HANDOFF_GENERATION_PREFIX = "generate-"
_HANDOFF_GENERATION_SUFFIX = "-handoff-bundles"
_HANDOFF_ENRICHMENT_PREFIX = "enrich-"
_HANDOFF_ENRICHMENT_SUFFIX = "-handoffs"

__all__ = [
    "BENCHMARK_PLAN_EXECUTION_RECORD_TYPE",
    "BENCHMARK_PLAN_SOURCE_RECORD_TYPE",
    "BenchmarkCommandContext",
    "BenchmarkCommandResult",
    "execute_benchmark_job_plan",
    "execute_benchmark_job_plan_json",
    "benchmark_command_results_to_record",
    "benchmark_plan_source_to_record",
    "benchmark_plan_source_payload_to_record",
    "write_benchmark_command_results_json",
    "main",
]


@dataclass(frozen=True, slots=True)
class BenchmarkCommandResult:
    name: str
    argv: tuple[str, ...]
    returncode: int
    skipped: bool = False
    error: str | None = None

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("name must be non-empty")
        if not self.argv:
            raise ValueError("argv must be non-empty")

    @property
    def ok(self) -> bool:
        return self.returncode == 0 and self.error is None


def execute_benchmark_job_plan(
    plan: Mapping[str, Any],
    *,
    dry_run: bool = False,
    cwd: str | Path | None = None,
    command_context: BenchmarkCommandContext | None = None,
    env: Mapping[str, str] | None = None,
    command_timeout_seconds: float | None = None,
) -> tuple[BenchmarkCommandResult, ...]:
    """Run plan commands in order, stopping at the first failure.

    ``command_context`` is entered around each command by name, so a driver can
    bring up the serving process a benchmark command needs and stop it afterwards;
    a context that fails records the command as failed. ``env`` replaces the
    inherited environment of every command when provided. Isolated-arm plans
    require ``command_context``: their merged record claims a separate serving
    process per arm, which only the driver's context can guarantee. A command
    that outlives ``command_timeout_seconds`` is killed and recorded as failed.
    """

    if plan.get("isolated_arm_jobs") is True and command_context is None and not dry_run:
        raise ValueError(
            "isolated-arm plans require a command_context that starts a separate serving "
            "process for each arm"
        )
    if command_timeout_seconds is not None and not (
        isinstance(command_timeout_seconds, (int, float))
        and not isinstance(command_timeout_seconds, bool)
        and command_timeout_seconds > 0
    ):
        raise ValueError("command_timeout_seconds must be positive")
    commands = tuple(_commands_from_plan(plan))
    results: list[BenchmarkCommandResult] = []
    for name, argv in commands:
        runtime_argv = _runtime_argv(argv)
        if dry_run:
            results.append(BenchmarkCommandResult(name=name, argv=runtime_argv, returncode=0, skipped=True))
            continue
        result = _run_plan_command(
            name,
            runtime_argv,
            cwd=cwd,
            env=env,
            command_context=command_context,
            command_timeout_seconds=command_timeout_seconds,
        )
        results.append(result)
        if result.returncode != 0:
            break
    return tuple(results)


def _run_plan_command(
    name: str,
    runtime_argv: tuple[str, ...],
    *,
    cwd: str | Path | None,
    env: Mapping[str, str] | None,
    command_context: BenchmarkCommandContext | None,
    command_timeout_seconds: float | None,
) -> BenchmarkCommandResult:
    completed: subprocess.CompletedProcess[bytes] | None = None
    timeout_error = ""
    try:
        with nullcontext() if command_context is None else command_context(name):
            try:
                completed = subprocess.run(
                    runtime_argv,
                    cwd=str(cwd) if cwd is not None else None,
                    check=False,
                    env=None if env is None else dict(env),
                    timeout=command_timeout_seconds,
                )
            except subprocess.TimeoutExpired:
                timeout_error = f"timed out after {command_timeout_seconds:g}s"
    except OSError as exc:
        return BenchmarkCommandResult(name=name, argv=runtime_argv, returncode=127, error=str(exc))
    except Exception as exc:
        if command_context is None:
            raise
        return BenchmarkCommandResult(
            name=name,
            argv=runtime_argv,
            returncode=1,
            error=f"{type(exc).__name__}: {exc}",
        )
    if completed is None:
        return BenchmarkCommandResult(
            name=name,
            argv=runtime_argv,
            returncode=124 if timeout_error else 1,
            error=timeout_error or "command context suppressed the command's exception",
        )
    return BenchmarkCommandResult(name=name, argv=runtime_argv, returncode=completed.returncode)


def execute_benchmark_job_plan_json(
    path: str | Path,
    *,
    dry_run: bool = False,
    cwd: str | Path | None = None,
    command_timeout_seconds: float | None = None,
) -> tuple[BenchmarkCommandResult, ...]:
    return execute_benchmark_job_plan(
        _plan_from_payload(_plan_payload_for(path)),
        dry_run=dry_run,
        cwd=cwd,
        command_timeout_seconds=command_timeout_seconds,
    )


def benchmark_command_results_to_record(
    results: Sequence[BenchmarkCommandResult],
    *,
    plan_source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    record = {
        "record_type": BENCHMARK_PLAN_EXECUTION_RECORD_TYPE,
        "ok": all(result.ok for result in results),
        "commands": [
            {
                "name": result.name,
                "argv": list(result.argv),
                "returncode": result.returncode,
                "skipped": result.skipped,
                "error": result.error,
            }
            for result in results
        ],
    }
    if plan_source is not None:
        record["plan_source"] = dict(plan_source)
    return record


def benchmark_plan_source_to_record(path: str | Path) -> dict[str, Any]:
    path_text = str(path)
    payload = _read_plan_payload(path)
    return benchmark_plan_source_payload_to_record(path_text, _driver_path(path), payload)


def benchmark_plan_source_payload_to_record(path: str, driver_path: str | Path, payload: bytes) -> dict[str, Any]:
    record: dict[str, Any] = {
        "record_type": BENCHMARK_PLAN_SOURCE_RECORD_TYPE,
        "path": path,
        "driver_path": str(driver_path),
        "size_bytes": len(payload),
        "sha256": hashlib.sha256(payload).hexdigest(),
    }
    try:
        parsed = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return record
    if isinstance(parsed, Mapping):
        for field_name in ("plan_version", "suite_id", "model_id", "hardware_target"):
            if isinstance(parsed.get(field_name), str) and parsed[field_name]:
                record[field_name] = parsed[field_name]
        commands = parsed.get("commands")
        if isinstance(commands, Sequence) and not isinstance(commands, (str, bytes, bytearray)):
            record["command_count"] = len(commands)
            handoff_generation_datasets = _handoff_command_datasets(
                commands,
                prefix=_HANDOFF_GENERATION_PREFIX,
                suffix=_HANDOFF_GENERATION_SUFFIX,
            )
            if handoff_generation_datasets:
                record["benchmark_handoff_generation_datasets"] = list(handoff_generation_datasets)
            handoff_enrichment_datasets = _handoff_command_datasets(
                commands,
                prefix=_HANDOFF_ENRICHMENT_PREFIX,
                suffix=_HANDOFF_ENRICHMENT_SUFFIX,
            )
            if handoff_enrichment_datasets:
                record["benchmark_handoff_enrichment_datasets"] = list(handoff_enrichment_datasets)
    return record


def _handoff_command_datasets(
    commands: Sequence[Any],
    *,
    prefix: str,
    suffix: str,
) -> tuple[str, ...]:
    datasets: list[str] = []
    seen: set[str] = set()
    for command in commands:
        if not isinstance(command, Mapping):
            continue
        name = command.get("name")
        if not isinstance(name, str) or not name.startswith(prefix) or not name.endswith(suffix):
            continue
        dataset = name[len(prefix) : -len(suffix)]
        if dataset not in SUPPORTED_V1_DATASETS or dataset in seen:
            continue
        seen.add(dataset)
        datasets.append(dataset)
    return tuple(datasets)


def write_benchmark_command_results_json(
    results: Sequence[BenchmarkCommandResult],
    path: str | Path,
    *,
    plan_source: Mapping[str, Any] | None = None,
) -> None:
    output_path = _driver_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    record = _benchmark_command_results_to_record(results, plan_source=plan_source)
    output_path.write_text(
        json.dumps(record, indent=2, sort_keys=True) + "\n"
    )


def _benchmark_command_results_to_record(
    results: Sequence[BenchmarkCommandResult],
    *,
    plan_source: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if _accepts_plan_source(benchmark_command_results_to_record):
        record = benchmark_command_results_to_record(results, plan_source=plan_source)
    else:
        record = benchmark_command_results_to_record(results)
    _ensure_plan_source(record, plan_source)
    return record


def _accepts_plan_source(function: Callable[..., object]) -> bool:
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return True
    return "plan_source" in parameters or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def _ensure_plan_source(record: dict[str, Any], plan_source: Mapping[str, Any] | None) -> None:
    if plan_source is not None:
        record.setdefault("plan_source", dict(plan_source))


def _write_benchmark_command_results_json(
    results: Sequence[BenchmarkCommandResult],
    path: str | Path,
    *,
    plan_source: Mapping[str, Any] | None = None,
) -> None:
    if _accepts_plan_source(write_benchmark_command_results_json):
        write_benchmark_command_results_json(results, path, plan_source=plan_source)
        return
    write_benchmark_command_results_json(results, path)
    _patch_result_json_plan_source(path, plan_source)


def _patch_result_json_plan_source(path: str | Path, plan_source: Mapping[str, Any] | None) -> None:
    if plan_source is None:
        return
    output_path = _driver_path(path)
    record = json.loads(output_path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError("command execution result JSON root must be an object")
    _ensure_plan_source(record, plan_source)
    output_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")


def _commands_from_plan(plan: Mapping[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
    _reject_unsupported_keys(plan, _BENCHMARK_JOB_PLAN_KEYS, label="Benchmark plan JSON")
    if "experiment" in plan:
        _validate_experiment_record(plan["experiment"])
    raw_commands = plan.get("commands")
    if not isinstance(raw_commands, Sequence) or isinstance(raw_commands, (str, bytes)):
        raise ValueError("Benchmark plan JSON must include a commands array")
    commands: list[tuple[str, tuple[str, ...]]] = []
    for index, raw_command in enumerate(raw_commands):
        if not isinstance(raw_command, Mapping):
            raise ValueError(f"commands[{index}] must be an object")
        _reject_unsupported_keys(
            raw_command,
            _BENCHMARK_JOB_PLAN_COMMAND_KEYS,
            label=f"commands[{index}]",
        )
        name = raw_command.get("name")
        if not isinstance(name, str) or not name:
            raise ValueError(f"commands[{index}].name must be non-empty")
        raw_argv = raw_command.get("argv")
        if not isinstance(raw_argv, Sequence) or isinstance(raw_argv, (str, bytes)) or not raw_argv:
            raise ValueError(f"commands[{index}].argv must be a non-empty array")
        argv = tuple(_argv_item(item, command_index=index, item_index=item_index) for item_index, item in enumerate(raw_argv))
        commands.append((name, argv))
    return commands


def _validate_experiment_record(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("Benchmark plan JSON experiment must be an object")
    _reject_unsupported_keys(
        value,
        _BENCHMARK_JOB_PLAN_EXPERIMENT_KEYS,
        label="Benchmark plan JSON experiment",
    )
    for flag in ("evict_page_cache_before_requests", "warm_page_cache_before_requests"):
        if type(value.get(flag, False)) is not bool:
            raise ValueError(f"Benchmark plan JSON experiment.{flag} must be a boolean")
    if value.get("evict_page_cache_before_requests") and value.get("warm_page_cache_before_requests"):
        raise ValueError(
            "Benchmark plan JSON experiment cannot both evict and warm the page cache"
        )
    for field_name in (
        "canonical_model_id",
        "lora_id",
        "serving_platform",
        "model_dtype",
        "model_quantization",
        "runtime_kv_dtype",
        "layout_version",
        "payload_axis_order",
        "key_position_encoding",
    ):
        if field_name not in value:
            continue
        field_value = value[field_name]
        if not isinstance(field_value, str) or (
            field_name != "canonical_model_id" and not field_value
        ):
            raise ValueError(
                f"Benchmark plan JSON experiment.{field_name} must be a string"
            )
    for field_name in (
        "block_size",
        "rope_rotary_dim",
        "tensor_parallel_size",
        "pipeline_parallel_size",
    ):
        field_value = value.get(field_name)
        if field_value is not None and (
            type(field_value) is not int or field_value <= 0
        ):
            raise ValueError(
                f"Benchmark plan JSON experiment.{field_name} must be a positive integer or null"
            )
    rope_theta = value.get("rope_theta")
    rope_rotary_dim = value.get("rope_rotary_dim")
    if (rope_theta is None) != (rope_rotary_dim is None):
        raise ValueError(
            "Benchmark plan JSON experiment rope_theta and rope_rotary_dim must be provided together"
        )
    if rope_theta is not None and (
        isinstance(rope_theta, bool)
        or not isinstance(rope_theta, (int, float))
        or not math.isfinite(rope_theta)
        or rope_theta <= 0
    ):
        raise ValueError(
            "Benchmark plan JSON experiment.rope_theta must be a positive finite number or null"
        )
    if rope_rotary_dim is not None and rope_rotary_dim % 2:
        raise ValueError(
            "Benchmark plan JSON experiment.rope_rotary_dim must be a positive even integer"
        )
    if value.get("key_position_encoding") == "pre_rope" and rope_theta is None:
        raise ValueError(
            "Benchmark plan JSON pre_rope experiment requires RoPE geometry"
        )


def _reject_unsupported_keys(record: Mapping[str, Any], allowed_keys: frozenset[str], *, label: str) -> None:
    unsupported = sorted(str(key) for key in record if key not in allowed_keys)
    if unsupported:
        raise ValueError(f"{label} has unsupported keys: {unsupported}")


def _runtime_argv(argv: tuple[str, ...]) -> tuple[str, ...]:
    if argv[0] in {"python", "python3"}:
        return (sys.executable, *argv[1:])
    return argv


def _argv_item(value: Any, *, command_index: int, item_index: int) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"commands[{command_index}].argv[{item_index}] must be a non-empty string")
    return value


def _driver_path(path: str | Path) -> Path:
    return local_path(str(path))


def _read_plan_payload(path: str | Path) -> bytes:
    return _driver_path(path).read_bytes()


def _plan_payload_for(path: str | Path) -> bytes:
    preloaded = _PRELOADED_PLAN_PAYLOAD.get()
    path_text = str(path)
    if preloaded is not None and preloaded[0] == path_text:
        return preloaded[1]
    return _read_plan_payload(path)


def _plan_from_payload(payload: bytes) -> Mapping[str, Any]:
    plan = json.loads(payload.decode("utf-8"))
    if not isinstance(plan, Mapping):
        raise ValueError("Benchmark plan JSON root must be an object")
    return plan


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Execute a V1 benchmark command plan JSON.")
    parser.add_argument("--plan-json", required=True, help="Benchmark plan JSON produced by benchmark_plan.")
    parser.add_argument("--cwd", help="Optional working directory for all plan commands.")
    parser.add_argument("--dry-run", action="store_true", help="Validate and report commands without running them.")
    parser.add_argument("--result-json", help="Optional path for command execution result JSON.")
    parser.add_argument(
        "--command-timeout-seconds",
        type=float,
        help="Kill and fail any plan command that runs longer than this.",
    )
    args = parser.parse_args(argv)

    try:
        plan_payload = _read_plan_payload(args.plan_json)
        plan_source = benchmark_plan_source_payload_to_record(args.plan_json, _driver_path(args.plan_json), plan_payload)
        token = _PRELOADED_PLAN_PAYLOAD.set((args.plan_json, plan_payload))
        try:
            results = execute_benchmark_job_plan_json(
                args.plan_json,
                dry_run=args.dry_run,
                cwd=args.cwd,
                command_timeout_seconds=args.command_timeout_seconds,
            )
        finally:
            _PRELOADED_PLAN_PAYLOAD.reset(token)
        record = _benchmark_command_results_to_record(results, plan_source=plan_source)
        if args.result_json:
            _write_benchmark_command_results_json(results, args.result_json, plan_source=plan_source)
        else:
            print(json.dumps(record, indent=2, sort_keys=True))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, sort_keys=True))
        return 1
    return 0 if record["ok"] else 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
