"""Databricks runs/submit payload helpers for the Qwen3 vLLM smoke benchmark."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from document_kv_cache._hardware_targets import (
    HARDWARE_TARGET_AWS_SINGLE_NODE_GPU_PREFIXES,
    SUPPORTED_V1_HARDWARE_TARGETS,
    databricks_node_type_for_hardware_target,
    validate_aws_single_node_gpu_type,
    validate_aws_single_node_gpu_type_for_hardware_target,
    validate_v1_hardware_target,
)
from document_kv_cache.databricks_job import (
    DEFAULT_AWS_SINGLE_NODE_GPU_NODE_TYPE,
    DEFAULT_DATABRICKS_DATA_SECURITY_MODE,
    DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS,
    DEFAULT_DATABRICKS_SPARK_VERSION,
    DEFAULT_DATABRICKS_TASK_MAX_RETRIES,
    DatabricksSingleNodeGPUClusterConfig,
    _spark_env_vars_from_cli,
    _validated_databricks_run_timeout_seconds,
    _validated_spark_env_vars,
    build_single_node_gpu_cluster,
)
from document_kv_cache.engine_protocol import DEFAULT_PAYLOAD_CHUNK_DIGEST
from document_kv_cache.quality_v2 import QUALITY_V2_MAX_TOKENS
from document_kv_cache.vllm_smoke import (
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_LOCAL_ROOT,
    DEFAULT_MAX_MODEL_LEN,
    RELEASE_GPU_MEMORY_UTILIZATION,
    RELEASE_MAX_MODEL_LEN,
    SERVER_HOST,
    SERVER_PORT,
    VLLMReleaseBenchmarkConfig,
    _add_release_benchmark_arguments,
    _further_releases_from_args,
    _release_benchmark_config_from_args,
    parse_dataset_specs,
    resolve_release_sized_defaults,
    validate_further_releases,
)


DEFAULT_DATABRICKS_VLLM_SMOKE_RUN_NAME = "cachet-vllm-smoke"
DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY = "document_kv_vllm_smoke"
DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE = "cachet-vllm-smoke"
VLLM_SMOKE_RUNNER_SCRIPT = """from __future__ import annotations

import argparse
import os
import subprocess
import sys


def _cluster_file_path(uri: str) -> str:
    if uri.startswith("dbfs:/"):
        return "/dbfs/" + uri.removeprefix("dbfs:/").lstrip("/")
    return uri


def _install_package_wheel(argv: list[str]) -> list[str]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--package-wheel-uri")
    args, remaining = parser.parse_known_args(argv)
    if args.package_wheel_uri:
        package_wheel_path = _cluster_file_path(args.package_wheel_uri)
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", package_wheel_path]
        )
        os.environ["DOCUMENT_KV_PACKAGE_INSTALL_SPEC"] = package_wheel_path
    return remaining


if __name__ == "__main__":
    remaining_args = _install_package_wheel(sys.argv[1:])
    from document_kv_cache.vllm_smoke import main

    exit_code = main(remaining_args)
    if exit_code:
        raise SystemExit(exit_code)
"""

__all__ = [
    "DEFAULT_DATABRICKS_VLLM_SMOKE_RUN_NAME",
    "DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY",
    "DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE",
    "VLLM_SMOKE_RUNNER_SCRIPT",
    "DatabricksVLLMSmokeJobConfig",
    "build_databricks_vllm_smoke_run_submit_payload",
    "write_databricks_vllm_smoke_run_submit_json",
    "write_databricks_vllm_smoke_runner_script",
    "main",
]


@dataclass(frozen=True, slots=True)
class DatabricksVLLMSmokeJobConfig:
    benchmark_id: str
    output_dir: str
    runner_python_file: str
    run_name: str = DEFAULT_DATABRICKS_VLLM_SMOKE_RUN_NAME
    task_key: str = DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY
    run_timeout_seconds: int = DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS
    hardware_target: str | None = None
    node_type_id: str = DEFAULT_AWS_SINGLE_NODE_GPU_NODE_TYPE
    spark_version: str = DEFAULT_DATABRICKS_SPARK_VERSION
    data_security_mode: str = DEFAULT_DATABRICKS_DATA_SECURITY_MODE
    single_user_name: str | None = None
    wheel_uri: str | None = None
    max_tokens: int = QUALITY_V2_MAX_TOKENS
    timeout_seconds: float = 240.0
    import_probe_timeout_seconds: float = 180.0
    server_start_timeout_seconds: float = 480.0
    local_root: str = str(DEFAULT_LOCAL_ROOT)
    server_host: str = SERVER_HOST
    server_port: int = SERVER_PORT
    client_host: str = SERVER_HOST
    max_model_len: int | None = None
    max_num_seqs: int = 2
    gpu_memory_utilization: float | None = None
    benchmark_repeats: int = 1
    payload_cache_max_bytes: int = 0
    dataset_specs: tuple[str, ...] = ()
    benchmark_handoff_generator_factory: str | None = None
    benchmark_handoff_output_dir: str | None = None
    benchmark_handoff_dtype: str = "bfloat16"
    benchmark_handoff_align_bytes: int = 4096
    release_benchmark: VLLMReleaseBenchmarkConfig | None = None
    further_releases: tuple[VLLMReleaseBenchmarkConfig, ...] = ()
    availability: str = "ON_DEMAND"
    zone_id: str = "auto"
    custom_tags: Mapping[str, str] = field(default_factory=dict)
    spark_env_vars: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.benchmark_id:
            raise ValueError("benchmark_id must be non-empty")
        if not self.output_dir:
            raise ValueError("output_dir must be non-empty")
        if not self.runner_python_file:
            raise ValueError("runner_python_file must be non-empty")
        if not self.run_name:
            raise ValueError("run_name must be non-empty")
        if not self.task_key:
            raise ValueError("task_key must be non-empty")
        _validated_databricks_run_timeout_seconds(self.run_timeout_seconds)
        object.__setattr__(
            self,
            "hardware_target",
            _resolve_hardware_target(self.hardware_target, self.node_type_id),
        )
        if self.wheel_uri is not None and not self.wheel_uri:
            raise ValueError("wheel_uri must be non-empty when provided")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.import_probe_timeout_seconds <= 0:
            raise ValueError("import_probe_timeout_seconds must be positive")
        if self.server_start_timeout_seconds <= 0:
            raise ValueError("server_start_timeout_seconds must be positive")
        if not self.local_root:
            raise ValueError("local_root must be non-empty")
        if not self.server_host:
            raise ValueError("server_host must be non-empty")
        if not 0 < self.server_port < 65536:
            raise ValueError("server_port must be between 1 and 65535")
        if not self.client_host:
            raise ValueError("client_host must be non-empty")
        max_model_len, gpu_memory_utilization = resolve_release_sized_defaults(
            self.max_model_len,
            self.gpu_memory_utilization,
            release=self.release_benchmark is not None,
        )
        object.__setattr__(self, "max_model_len", max_model_len)
        object.__setattr__(self, "gpu_memory_utilization", gpu_memory_utilization)
        if self.max_num_seqs <= 0:
            raise ValueError("max_num_seqs must be positive")
        if isinstance(self.benchmark_repeats, bool) or not isinstance(self.benchmark_repeats, int):
            raise TypeError("benchmark_repeats must be a positive integer")
        if self.benchmark_repeats <= 0:
            raise ValueError("benchmark_repeats must be a positive integer")
        if isinstance(self.payload_cache_max_bytes, bool) or not isinstance(self.payload_cache_max_bytes, int):
            raise TypeError("payload_cache_max_bytes must be a non-negative integer")
        if self.payload_cache_max_bytes < 0:
            raise ValueError("payload_cache_max_bytes must be a non-negative integer")
        object.__setattr__(self, "dataset_specs", tuple(self.dataset_specs))
        if self.dataset_specs:
            parse_dataset_specs(self.dataset_specs)
        if self.benchmark_handoff_generator_factory is not None:
            if not self.benchmark_handoff_generator_factory.strip():
                raise ValueError("benchmark_handoff_generator_factory must be non-empty when provided")
            if not self.dataset_specs:
                raise ValueError("benchmark_handoff_generator_factory requires prepared dataset specs")
        if self.benchmark_handoff_output_dir is not None and not self.benchmark_handoff_output_dir:
            raise ValueError("benchmark_handoff_output_dir must be non-empty when provided")
        if self.benchmark_handoff_output_dir is not None and self.benchmark_handoff_generator_factory is None:
            raise ValueError("benchmark_handoff_output_dir requires benchmark_handoff_generator_factory")
        if not self.benchmark_handoff_dtype:
            raise ValueError("benchmark_handoff_dtype must be non-empty")
        if type(self.benchmark_handoff_align_bytes) is not int or self.benchmark_handoff_align_bytes <= 0:
            raise ValueError("benchmark_handoff_align_bytes must be a positive integer")
        if self.release_benchmark is not None:
            if not isinstance(self.release_benchmark, VLLMReleaseBenchmarkConfig):
                raise TypeError("release_benchmark must be a VLLMReleaseBenchmarkConfig")
            if self.dataset_specs or self.benchmark_handoff_generator_factory is not None:
                raise ValueError(
                    "release_benchmark prepares its own datasets and handoffs; "
                    "do not combine it with dataset_specs or benchmark handoff generation"
                )
            if self.payload_cache_max_bytes:
                raise ValueError("release_benchmark requires the payload cache to be disabled for cold reads")
            if self.max_num_seqs < max(self.release_benchmark.request_parallelism):
                raise ValueError("max_num_seqs must cover the highest release request_parallelism level")
        object.__setattr__(self, "further_releases", tuple(self.further_releases))
        if self.further_releases:
            validate_further_releases(self.release_benchmark, self.further_releases)
        object.__setattr__(self, "spark_env_vars", _validated_spark_env_vars(self.spark_env_vars))
        _DEFAULT_CLUSTER_CONFIG_FROM_VLLM_SMOKE_JOB(self)


def build_databricks_vllm_smoke_run_submit_payload(config: DatabricksVLLMSmokeJobConfig) -> dict[str, Any]:
    cluster = build_single_node_gpu_cluster(_cluster_config_from_vllm_smoke_job(config))
    if config.spark_env_vars:
        cluster["spark_env_vars"] = dict(config.spark_env_vars)
    task: dict[str, Any] = {
        "task_key": config.task_key,
        "timeout_seconds": config.run_timeout_seconds,
        "max_retries": DEFAULT_DATABRICKS_TASK_MAX_RETRIES,
        "new_cluster": cluster,
        "spark_python_task": {
            "python_file": config.runner_python_file,
            "parameters": _runner_parameters(config),
        },
    }
    if config.wheel_uri is not None:
        task["spark_python_task"]["parameters"].extend(["--package-wheel-uri", config.wheel_uri])
    return {
        "run_name": config.run_name,
        "timeout_seconds": config.run_timeout_seconds,
        "tasks": [task],
    }


def write_databricks_vllm_smoke_run_submit_json(
    config: DatabricksVLLMSmokeJobConfig,
    path: str | Path,
) -> None:
    Path(path).write_text(
        json.dumps(build_databricks_vllm_smoke_run_submit_payload(config), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_databricks_vllm_smoke_runner_script(path: str | Path) -> None:
    Path(path).write_text(VLLM_SMOKE_RUNNER_SCRIPT, encoding="utf-8")


def _cluster_config_from_vllm_smoke_job(config: DatabricksVLLMSmokeJobConfig) -> DatabricksSingleNodeGPUClusterConfig:
    return DatabricksSingleNodeGPUClusterConfig(
        purpose=DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
        node_type_id=config.node_type_id,
        spark_version=config.spark_version,
        data_security_mode=config.data_security_mode,
        single_user_name=config.single_user_name,
        availability=config.availability,
        zone_id=config.zone_id,
        custom_tags=config.custom_tags,
    )


_DEFAULT_CLUSTER_CONFIG_FROM_VLLM_SMOKE_JOB = _cluster_config_from_vllm_smoke_job


def _resolve_hardware_target(hardware_target: str | None, node_type_id: str) -> str:
    if hardware_target is not None:
        validate_v1_hardware_target(hardware_target)
        validate_aws_single_node_gpu_type_for_hardware_target(node_type_id, hardware_target)
        return hardware_target
    validate_aws_single_node_gpu_type(node_type_id)
    lowered = node_type_id.lower()
    for target, prefixes in HARDWARE_TARGET_AWS_SINGLE_NODE_GPU_PREFIXES.items():
        if lowered.startswith(prefixes):
            return target
    raise ValueError(f"Unable to derive V1 hardware target from node_type_id {node_type_id!r}")


def _runner_parameters(config: DatabricksVLLMSmokeJobConfig) -> list[str]:
    parameters = [
        "--benchmark-id",
        config.benchmark_id,
        "--output-dir",
        config.output_dir,
        "--max-tokens",
        str(config.max_tokens),
        "--timeout-seconds",
        str(config.timeout_seconds),
        "--import-probe-timeout-seconds",
        str(config.import_probe_timeout_seconds),
        "--server-start-timeout-seconds",
        str(config.server_start_timeout_seconds),
        "--local-root",
        config.local_root,
        "--server-host",
        config.server_host,
        "--server-port",
        str(config.server_port),
        "--client-host",
        config.client_host,
        "--max-model-len",
        str(config.max_model_len),
        "--max-num-seqs",
        str(config.max_num_seqs),
        "--gpu-memory-utilization",
        str(config.gpu_memory_utilization),
        "--hardware-target",
        str(config.hardware_target),
        "--benchmark-repeats",
        str(config.benchmark_repeats),
    ]
    if config.payload_cache_max_bytes:
        parameters.extend(["--payload-cache-max-bytes", str(config.payload_cache_max_bytes)])
    for dataset_spec in config.dataset_specs:
        parameters.extend(["--dataset", dataset_spec])
    if config.benchmark_handoff_generator_factory is not None:
        parameters.extend(
            [
                "--benchmark-handoff-generator-factory",
                config.benchmark_handoff_generator_factory,
                "--benchmark-handoff-dtype",
                config.benchmark_handoff_dtype,
                "--benchmark-handoff-align-bytes",
                str(config.benchmark_handoff_align_bytes),
            ]
        )
        if config.benchmark_handoff_output_dir is not None:
            parameters.extend(["--benchmark-handoff-output-dir", config.benchmark_handoff_output_dir])
    release = config.release_benchmark
    if release is not None:
        for raw_spec in release.raw_dataset_specs:
            parameters.extend(["--release-raw-dataset", raw_spec])
        parameters.extend(
            [
                "--release-cache-method",
                release.cache_method,
                "--release-generator-factory",
                release.generator_factory,
                "--release-model-revision",
                release.model_revision,
                "--release-warmups",
                str(release.warmups),
                "--release-limit-per-dataset",
                str(release.limit_per_dataset),
                "--release-cold-load-strategy",
                release.cold_load_strategy,
            ]
        )
        if release.cold_load_readers is not None:
            parameters.extend(["--release-cold-load-readers", str(release.cold_load_readers)])
        for flag, value in (
            ("--release-method-config-digest", release.method_config_digest),
            ("--release-kv-packet-adapter-path", release.kv_packet_adapter_path),
            ("--release-kv-packet-adapter-sha256", release.kv_packet_adapter_sha256),
            ("--release-kv-packet-adapter-source", release.kv_packet_adapter_source),
            ("--release-attuner-checkpoint", release.attuner_checkpoint),
            ("--release-attuner-checkpoint-sha256", release.attuner_checkpoint_sha256),
        ):
            if value:
                parameters.extend([flag, value])
        if release.request_parallelism != (1,):
            parameters.extend(
                ["--release-request-parallelism", ",".join(str(level) for level in release.request_parallelism)]
            )
        if release.force_output_length:
            parameters.append("--release-force-output-length")
        if release.input_tokens_target is not None:
            parameters.extend(["--release-input-tokens-target", str(release.input_tokens_target)])
        if release.chunk_digest != DEFAULT_PAYLOAD_CHUNK_DIGEST:
            parameters.extend(["--release-chunk-digest", release.chunk_digest])
        if release.kv_scale_table:
            parameters.extend(["--release-kv-scale-table", release.kv_scale_table, "--release-kv-scale-table-sha256", release.kv_scale_table_sha256])
        if release.payload_residency != "cold":
            parameters.extend(["--release-payload-residency", release.payload_residency])
        for further in config.further_releases:
            parameters.extend(["--release-further-arm-json", json.dumps(further.arm_record(), sort_keys=True)])
    return parameters


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Emit a Databricks runs/submit payload for a V1 AWS single-node GPU vLLM smoke."
    )
    parser.add_argument("--benchmark-id", required=True)
    parser.add_argument("--output-dir", required=True, help="Cluster-visible output directory for smoke artifacts.")
    parser.add_argument("--runner-python-file", required=True, help="Cluster-visible runner script path or URI.")
    parser.add_argument("--run-name", default=DEFAULT_DATABRICKS_VLLM_SMOKE_RUN_NAME)
    parser.add_argument("--task-key", default=DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY)
    parser.add_argument(
        "--run-timeout-seconds",
        type=int,
        default=DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS,
        help="Databricks cancels the run after this many seconds; the task is never retried.",
    )
    parser.add_argument(
        "--hardware-target",
        choices=SUPPORTED_V1_HARDWARE_TARGETS,
        help="V1 hardware target used to derive --node-type-id when it is omitted.",
    )
    parser.add_argument(
        "--node-type-id",
        help="Databricks node type override. Must match --hardware-target when provided.",
    )
    parser.add_argument("--spark-version", default=DEFAULT_DATABRICKS_SPARK_VERSION)
    parser.add_argument("--data-security-mode", default=DEFAULT_DATABRICKS_DATA_SECURITY_MODE)
    parser.add_argument("--single-user-name", help="Required when --data-security-mode SINGLE_USER.")
    parser.add_argument("--wheel-uri", help="Optional cluster-visible wheel URI to install before the task.")
    parser.add_argument("--max-tokens", type=int, default=QUALITY_V2_MAX_TOKENS)
    parser.add_argument("--timeout-seconds", type=float, default=240.0)
    parser.add_argument("--import-probe-timeout-seconds", type=float, default=180.0)
    parser.add_argument("--server-start-timeout-seconds", type=float, default=480.0)
    parser.add_argument("--local-root", default=str(DEFAULT_LOCAL_ROOT))
    parser.add_argument("--server-host", default=SERVER_HOST)
    parser.add_argument("--server-port", type=int, default=SERVER_PORT)
    parser.add_argument("--client-host", default=SERVER_HOST)
    parser.add_argument(
        "--max-model-len",
        type=int,
        help=f"Defaults to {DEFAULT_MAX_MODEL_LEN}, or {RELEASE_MAX_MODEL_LEN} with --release-raw-dataset.",
    )
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        help=(
            f"Defaults to {DEFAULT_GPU_MEMORY_UTILIZATION}, or {RELEASE_GPU_MEMORY_UTILIZATION} "
            "with --release-raw-dataset."
        ),
    )
    parser.add_argument(
        "--benchmark-repeats",
        type=int,
        default=1,
        help=(
            "Number of baseline/cache arm repeats per benchmark example. "
            "Use values greater than 1 for hot-document cache measurements."
        ),
    )
    parser.add_argument(
        "--payload-cache-max-bytes",
        type=int,
        default=0,
        help=(
            "Optional byte budget for the vLLM provider's in-process payload URI cache. "
            "Use 0 to disable."
        ),
    )
    parser.add_argument(
        "--dataset",
        action="append",
        default=None,
        help="Prepared V1 benchmark dataset in DATASET=JSONL_PATH form. Repeat for all four V1 datasets.",
    )
    parser.add_argument(
        "--benchmark-handoff-generator-factory",
        help=(
            "Generate Cachet handoff bundles inside the vLLM task before serving. "
            "Value must be a module:callable returning a KVChunkGenerator."
        ),
    )
    parser.add_argument(
        "--benchmark-handoff-output-dir",
        help="Cluster-visible output directory for generated handoff bundles and enriched JSONL.",
    )
    parser.add_argument("--benchmark-handoff-dtype", default="bfloat16")
    parser.add_argument("--benchmark-handoff-align-bytes", type=int, default=4096)
    _add_release_benchmark_arguments(
        parser,
        raw_dataset_help=(
            "Run the publication release benchmark from this cluster-visible raw V1 dataset. "
            "Repeat for all four V1 datasets."
        ),
    )
    parser.add_argument(
        "--spark-env-var",
        action="append",
        default=None,
        help=(
            "Non-secret Databricks cluster spark_env_vars entry for runtime configuration, "
            "in KEY=VALUE form. Repeat for values such as CACHET_TRANSFORMERS_DEVICE=cuda."
        ),
    )
    parser.add_argument("--output-json", help="Write the runs/submit payload to this path instead of stdout.")
    parser.add_argument("--runner-script-output", help="Write the tiny vLLM smoke runner script to this path.")
    args = parser.parse_args(argv)

    try:
        release_benchmark = _release_benchmark_config_from_args(args)
        config = DatabricksVLLMSmokeJobConfig(
            benchmark_id=args.benchmark_id,
            output_dir=args.output_dir,
            runner_python_file=args.runner_python_file,
            run_name=args.run_name,
            task_key=args.task_key,
            run_timeout_seconds=args.run_timeout_seconds,
            node_type_id=databricks_node_type_for_hardware_target(args.hardware_target, args.node_type_id),
            hardware_target=args.hardware_target,
            spark_version=args.spark_version,
            data_security_mode=args.data_security_mode,
            single_user_name=args.single_user_name,
            wheel_uri=args.wheel_uri,
            max_tokens=args.max_tokens,
            timeout_seconds=args.timeout_seconds,
            import_probe_timeout_seconds=args.import_probe_timeout_seconds,
            server_start_timeout_seconds=args.server_start_timeout_seconds,
            local_root=args.local_root,
            server_host=args.server_host,
            server_port=args.server_port,
            client_host=args.client_host,
            max_model_len=args.max_model_len,
            max_num_seqs=args.max_num_seqs,
            gpu_memory_utilization=args.gpu_memory_utilization,
            benchmark_repeats=args.benchmark_repeats,
            payload_cache_max_bytes=args.payload_cache_max_bytes,
            dataset_specs=tuple(args.dataset or ()),
            benchmark_handoff_generator_factory=args.benchmark_handoff_generator_factory,
            benchmark_handoff_output_dir=args.benchmark_handoff_output_dir,
            benchmark_handoff_dtype=args.benchmark_handoff_dtype,
            benchmark_handoff_align_bytes=args.benchmark_handoff_align_bytes,
            release_benchmark=release_benchmark,
            further_releases=_further_releases_from_args(args, release_benchmark),
            spark_env_vars=_spark_env_vars_from_cli(args.spark_env_var or ()),
        )
        if args.runner_script_output:
            write_databricks_vllm_smoke_runner_script(args.runner_script_output)
        payload = build_databricks_vllm_smoke_run_submit_payload(config)
        if args.output_json:
            Path(args.output_json).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        else:
            print(json.dumps(payload, indent=2, sort_keys=True))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, sort_keys=True))
        return 1
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
