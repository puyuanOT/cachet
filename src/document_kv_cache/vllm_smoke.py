"""Databricks-friendly vLLM smoke benchmark for the V1 Qwen3 path."""

from __future__ import annotations

import argparse
import gc
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import platform
import shutil
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace
from typing import Any, cast
import urllib.error
import urllib.request
import uuid

from document_kv_cache._hardware_targets import validate_gpu_fingerprint_for_hardware_target
from document_kv_cache.benchmark_gates import VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE
from document_kv_cache.benchmark_handoff_derivation import VANILLA_PAYLOAD_METHODS
from document_kv_cache.benchmark_handoffs import (
    enrich_benchmark_jsonl_with_handoffs,
    generate_benchmark_handoff_bundles,
    load_benchmark_kv_chunk_generator,
)
from document_kv_cache.benchmark_plan import (
    ISOLATED_ARM_COMMAND_PREFIX,
    BenchmarkCommand,
    BenchmarkDatasetPath,
    BenchmarkJobPlan,
    BenchmarkPlanConfig,
    build_v1_benchmark_plan,
    write_benchmark_job_plan_json,
)
from document_kv_cache.benchmark_plan_executor import (
    BenchmarkCommandContext,
    BenchmarkCommandResult,
    benchmark_plan_source_payload_to_record,
    execute_benchmark_job_plan,
    write_benchmark_command_results_json,
)
from document_kv_cache.benchmark_runner import load_v1_jsonl_suite
from document_kv_cache.benchmarks import (
    BASELINE_PREFILL_ARM,
    CACHE_REUSE_ARM,
    DEFAULT_HARDWARE_TARGET,
    DOCUMENT_KV_CACHE_METHOD_PARAM,
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DOCUMENT_KV_HANDOFF_RECORD_PARAM,
    DOCUMENT_KV_PAYLOAD_URI_PARAM,
    DOCUMENT_KV_REQUEST_ID_PARAM,
    SUPPORTED_V1_HARDWARE_TARGETS,
    BenchmarkArm,
    baseline_prefill_arm,
    build_prompt_parts,
    method_benchmark_arm,
    validate_v1_hardware_target,
)
from document_kv_cache.engine_adapters import (
    ServingBackend,
    read_engine_adapter_request_json,
    validate_engine_adapter_request_record,
)
from document_kv_cache.engine_probe import _validate_local_payload_uri
from document_kv_cache.engine_protocol import (
    DEFAULT_PAYLOAD_CHUNK_DIGEST,
    PAYLOAD_CHUNK_DIGESTS,
    SCALED_INT8_DTYPE,
    KVLayout,
    kv_payload_axis_order_from_value,
    validate_payload_chunk_digest,
)
from document_kv_cache.artifact_identity import method_config_digest as compute_method_config_digest
from document_kv_cache.attuner import (
    CACHET_ATTUNER_CHECKPOINT_ENV,
    CACHET_ATTUNER_CHECKPOINT_SHA256_ENV,
    verify_reader_adapter_checkpoint,
)
from document_kv_cache.kv_scale_table import KV_SCALE_TABLE_ENV
from document_kv_cache.kv_packet import (
    CACHET_KV_PACKET_ADAPTER_PATH_ENV,
    CACHET_KV_PACKET_ADAPTER_SHA256_ENV,
    CACHET_KV_PACKET_ADAPTER_SOURCE_ENV,
)
from document_kv_cache.model_profiles import (
    QWEN3_4B_INSTRUCT_HF_MODEL_ID,
    QWEN3_4B_INSTRUCT_HF_REVISION,
    QWEN3_4B_ROPE_ROTARY_DIM,
    QWEN3_4B_ROPE_THETA,
    layout_for_model,
)
from document_kv_cache.methods import method_spec
from document_kv_cache.quality_v2 import QUALITY_V2_MAX_TOKENS
from document_kv_cache.selective_recompute import INFOFLOW_KV_RATIOS, selective_recompute_method_config
from document_kv_cache.storage import local_path
from document_kv_cache.serving_env import (
    FASTAPI_CONSTRAINT,
    HUGGINGFACE_HUB_CONSTRAINT,
    NUMPY_CONSTRAINT,
    PROMETHEUS_FASTAPI_INSTRUMENTATOR_CONSTRAINT,
    TOKENIZERS_CONSTRAINT,
    TRANSFORMERS_CONSTRAINT,
    VLLM_INSTALL_REQUIREMENTS,
    VLLM_PACKAGE_INDEX_URLS,
    VLLM_SERVING_ENVIRONMENT_PROFILE,
    VLLM_VERSION,
    serving_process_env,
)
from vllm_kv_injection.cold_load import (
    COLD_LOAD_READERS_ENV,
    COLD_LOAD_STRATEGIES,
    COLD_LOAD_STRATEGY_ENV,
    PARTIAL_LOAD_FRACTION_ENV,
    STREAMED_COLD_LOAD_STRATEGIES,
)
from vllm_kv_injection.selective_recompute import selection_count
from vllm_kv_injection.vllm_native_provider_constants import DOCUMENT_KV_RECOMPUTE_RECORD_TYPE
from vllm_kv_injection.vllm_transfer_config import (
    document_kv_transfer_config,
    document_kv_transfer_config_json,
)
from vllm_kv_injection.vllm_dynamic_connector import (
    DOCUMENT_KV_PROVIDER_FACTORY_CONFIG_KEY,
    DocumentKVConnector,
    NoOpDocumentKVProvider,
)

HF_MODEL_ID = QWEN3_4B_INSTRUCT_HF_MODEL_ID
SERVED_MODEL_NAME = "qwen3:4b-instruct"
SERVER_HOST = "127.0.0.1"
SERVER_PORT = 8000
BASELINE_PREFIX_CACHE_SALT = "cachet-baseline-prefill"
CACHE_PREFIX_CACHE_SALT = "cachet-kv-cache"
PREPARED_PREFIX_CACHE_SALT_MODE = "per_request"
SMOKE_DATASETS = ("biography", "hotpotqa", "musique", "niah")
DEFAULT_LOCAL_ROOT = Path("/local_disk0")
DOCUMENT_KV_PACKAGE_INSTALL_SPEC_ENV = "DOCUMENT_KV_PACKAGE_INSTALL_SPEC"
VLLM_USE_FLASHINFER_SAMPLER_ENV = "VLLM_USE_FLASHINFER_SAMPLER"
DOCUMENT_KV_EVICT_PAGE_CACHE_ENV = "DOCUMENT_KV_EVICT_PAGE_CACHE"
RELEASE_PAGE_CACHE_EVICTION = "external"
RELEASE_PAYLOAD_RESIDENCIES = ("cold", "resident")
# Cold-load sidecars each strategy reads; the others hash the whole payload.
RELEASE_COLD_LOAD_SIDECARS = {"parallel": "chunk_digests", "layerwise": "layer_major"}
# Strategies that read through the provider's reader pool. pipelined reads on
# one thread, but the pool's size, and so its read-ahead, follows the readers.
RELEASE_COLD_LOAD_READER_STRATEGIES = frozenset({*STREAMED_COLD_LOAD_STRATEGIES, "layerwise"})
# layerwise with 8 readers loaded fastest in the L4 cold-start canary. The
# provider's own default stays serial, which needs no sidecars.
RELEASE_COLD_LOAD_STRATEGY = "layerwise"
RELEASE_COLD_LOAD_READERS = 8
DEFAULT_MAX_MODEL_LEN = 4096
RELEASE_MAX_MODEL_LEN = 40960
DEFAULT_GPU_MEMORY_UTILIZATION = 0.85
# The provider stages each request's payload on the GPU outside vLLM's budget
# (about 4.5 GiB for a 32K-token NIAH document), which 0.80 leaves no room for
# on 24 GB GPUs.
RELEASE_GPU_MEMORY_UTILIZATION = 0.70
# Clears the 50-row release gate per dataset and covers NIAH's nine cells evenly;
# full datasets would not fit their handoffs on local disk.
RELEASE_LIMIT_PER_DATASET = 54
RELEASE_GENERATOR_FACTORY = (
    "document_kv_cache.transformers_generator:build_pre_rope_transformers_kv_chunk_generator"
)
RELEASE_CACHE_METHOD = "vanilla_prefill"
RELEASE_KV_PACKET_CACHE_METHOD = "kv_packet"
RELEASE_KV_PACKET_GENERATOR_FACTORY = "document_kv_cache.kv_packet:build_kv_packet_chunk_generator"
RELEASE_ATTUNER_CACHE_METHOD = "attuner"
RELEASE_ATTUNER_GENERATOR_FACTORY = "document_kv_cache.attuner:build_attuner_chunk_generator"
# These recompute part of each request's cached tokens; their artifacts always carry
# the method's own fixed configuration, so the release derives its digest.
RELEASE_SELECTIVE_RECOMPUTE_GENERATOR_FACTORIES = {
    method: f"document_kv_cache.selective_recompute:build_{method}_chunk_generator"
    for method in (*(method.value for method in INFOFLOW_KV_RATIOS), "cacheblend")
}
RELEASE_GENERATOR_FACTORIES = {
    RELEASE_CACHE_METHOD: RELEASE_GENERATOR_FACTORY,
    RELEASE_KV_PACKET_CACHE_METHOD: RELEASE_KV_PACKET_GENERATOR_FACTORY,
    RELEASE_ATTUNER_CACHE_METHOD: RELEASE_ATTUNER_GENERATOR_FACTORY,
    **RELEASE_SELECTIVE_RECOMPUTE_GENERATOR_FACTORIES,
}
# What sets one cache method's release run apart from another's on the same datasets.
RELEASE_ARM_FIELDS = (
    "cache_method",
    "method_config_digest",
    "kv_packet_adapter_path",
    "kv_packet_adapter_sha256",
    "kv_packet_adapter_source",
    "attuner_checkpoint",
    "attuner_checkpoint_sha256",
)
RELEASE_HANDOFF_DTYPE = "bfloat16"
RELEASE_MEASUREMENT_SCOPES = ("latency",)

__all__ = [
    "VLLM_VERSION",
    "TRANSFORMERS_CONSTRAINT",
    "HUGGINGFACE_HUB_CONSTRAINT",
    "TOKENIZERS_CONSTRAINT",
    "NUMPY_CONSTRAINT",
    "FASTAPI_CONSTRAINT",
    "PROMETHEUS_FASTAPI_INSTRUMENTATOR_CONSTRAINT",
    "HF_MODEL_ID",
    "SERVED_MODEL_NAME",
    "SMOKE_DATASETS",
    "DOCUMENT_KV_PACKAGE_INSTALL_SPEC_ENV",
    "DEFAULT_MAX_MODEL_LEN",
    "RELEASE_MAX_MODEL_LEN",
    "DEFAULT_GPU_MEMORY_UTILIZATION",
    "RELEASE_GPU_MEMORY_UTILIZATION",
    "RELEASE_LIMIT_PER_DATASET",
    "RELEASE_GENERATOR_FACTORY",
    "RELEASE_KV_PACKET_GENERATOR_FACTORY",
    "RELEASE_ATTUNER_GENERATOR_FACTORY",
    "RELEASE_GENERATOR_FACTORIES",
    "VLLMSmokeBenchmarkConfig",
    "VLLMPreparedHandoffGenerationConfig",
    "VLLMReleaseBenchmarkConfig",
    "run_vllm_smoke_benchmark",
    "run_vllm_release_benchmark",
    "build_release_benchmark_plan_config",
    "release_command_context",
    "release_generator_env",
    "gpu_hardware_fingerprint",
    "build_metadata",
    "build_vllm_native_provider_probe_record",
    "cuda_wheel_env_paths",
    "dependency_constraints",
    "dependency_index_args",
    "dependency_override_constraints",
    "document_kv_package_install_spec",
    "install_document_kv_package",
    "build_vllm_server_args",
    "document_kv_transfer_config_for_smoke",
    "build_benchmark_runner_args",
    "build_prompt_token_budget_rows",
    "prepared_benchmark_handoff_coverage_record",
    "validate_prepared_benchmark_handoffs",
    "run_prompt_token_budget_probe",
    "validate_prompt_token_budget",
    "write_prompt_token_budget_jsonl",
    "benchmark_dataset_paths",
    "write_smoke_datasets",
    "prepare_generated_benchmark_handoffs",
    "release_handoff_generation_resources",
    "smoke_dataset_records",
    "parse_dataset_specs",
    "dataset_args",
    "parse_args",
    "site_packages_dirs",
    "main",
]


@dataclass(frozen=True, slots=True)
class VLLMPreparedHandoffGenerationConfig:
    """Optional generation settings for prepared vLLM benchmark handoffs."""

    generator_factory: str
    output_dir: Path
    dtype: str = "bfloat16"
    align_bytes: int = 4096
    timeout_seconds: float = 1800.0
    require_artifact_contract: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.generator_factory, str) or not self.generator_factory.strip():
            raise ValueError("benchmark_handoff_generator_factory must be non-empty")
        if self.output_dir is None:
            raise ValueError("benchmark_handoff_output_dir must be provided")
        if not isinstance(self.dtype, str) or not self.dtype.strip():
            raise ValueError("benchmark_handoff_dtype must be non-empty")
        if type(self.align_bytes) is not int or self.align_bytes <= 0:
            raise ValueError("benchmark_handoff_align_bytes must be a positive integer")
        if self.timeout_seconds <= 0:
            raise ValueError("benchmark_handoff_timeout_seconds must be positive")
        if type(self.require_artifact_contract) is not bool:
            raise ValueError("benchmark_handoff_require_artifact_contract must be a boolean")
        object.__setattr__(self, "output_dir", Path(self.output_dir))

    def to_metadata(self) -> dict[str, object]:
        return {
            "generator_factory": self.generator_factory,
            "output_dir": str(self.output_dir),
            "dtype": self.dtype,
            "align_bytes": self.align_bytes,
            "timeout_seconds": self.timeout_seconds,
            "require_artifact_contract": self.require_artifact_contract,
        }


def resolve_release_sized_defaults(
    max_model_len: int | None,
    gpu_memory_utilization: float | None,
    *,
    release: bool,
) -> tuple[int, float]:
    """Fill unset vLLM sizing with the release values or the smoke defaults, then validate."""

    if max_model_len is None:
        max_model_len = RELEASE_MAX_MODEL_LEN if release else DEFAULT_MAX_MODEL_LEN
    if gpu_memory_utilization is None:
        gpu_memory_utilization = RELEASE_GPU_MEMORY_UTILIZATION if release else DEFAULT_GPU_MEMORY_UTILIZATION
    if max_model_len <= 0:
        raise ValueError("max_model_len must be positive")
    if not 0 < gpu_memory_utilization <= 1:
        raise ValueError("gpu_memory_utilization must be in (0, 1]")
    return max_model_len, gpu_memory_utilization


@dataclass(frozen=True, slots=True)
class VLLMReleaseBenchmarkConfig:
    """Publication-policy release benchmark driven by a V1 benchmark plan.

    The plan prepares raw datasets, generates and attaches handoffs, runs each
    arm against its own vLLM server, then merges and gates the comparison on
    cold-read latency.

    ``method_config_digest`` is the cache arm's declared method configuration;
    empty means the method's default (``{}``). The gate requires every artifact to
    carry it, so ``kv_packet``, whose configuration names its adapter, must declare
    it together with the adapter file, the adapter's digest, and its source.
    ``attuner`` declares it together with ``attuner_checkpoint``, the merged
    checkpoint directory the cache arm's vLLM server loads, and that checkpoint's
    ``merged_checkpoint_sha256``. The baseline arm serves the base model.
    ``infoflow_kv`` and ``cacheblend`` have one fixed configuration, so their digest
    is filled in, and each of their cache loads must have recomputed its tokens.

    ``request_parallelism`` lists closed-loop client concurrency levels. With more
    than one level, the handoffs are generated once and each arm runs once per
    level on a fresh vLLM server, and each level's plan, records, telemetry, and
    gate carry a ``-c<level>`` suffix. Requests are interleaved across examples
    whenever a run has more than one level or repeats each example, so no request
    reads the payload the previous request just read; a page the previous read
    leaves resident fails the request's cold attestation.
    ``force_output_length`` sends ``ignore_eos`` so every response emits exactly
    ``max_tokens`` tokens, and ``input_tokens_target`` makes the gate require every
    logical prompt to have that many tokens.
    ``payload_residency="resident"`` keeps the file each cache request loads resident
    in the OS page cache instead of evicting it, declares the ``page_cache_resident``
    cache state, and makes the gate require every cache load to find all of its pages
    resident. Such runs measure loads from host RAM and are not cold release evidence.
    """

    raw_dataset_specs: tuple[str, ...]
    generator_factory: str = RELEASE_GENERATOR_FACTORY
    cache_method: str = RELEASE_CACHE_METHOD
    model_revision: str = QWEN3_4B_INSTRUCT_HF_REVISION
    limit_per_dataset: int = RELEASE_LIMIT_PER_DATASET
    warmups: int = 1
    cold_load_strategy: str = RELEASE_COLD_LOAD_STRATEGY
    chunk_digest: str = DEFAULT_PAYLOAD_CHUNK_DIGEST
    kv_scale_table: str = ""
    kv_scale_table_sha256: str = ""
    cold_load_readers: int | None = None
    method_config_digest: str = ""
    kv_packet_adapter_path: str = ""
    kv_packet_adapter_sha256: str = ""
    kv_packet_adapter_source: str = ""
    attuner_checkpoint: str = ""
    attuner_checkpoint_sha256: str = ""
    request_parallelism: tuple[int, ...] = (1,)
    force_output_length: bool = False
    input_tokens_target: int | None = None
    payload_residency: str = "cold"

    def __post_init__(self) -> None:
        if self.payload_residency not in RELEASE_PAYLOAD_RESIDENCIES:
            raise ValueError(f"release payload_residency must be one of {', '.join(RELEASE_PAYLOAD_RESIDENCIES)}")
        object.__setattr__(self, "raw_dataset_specs", tuple(self.raw_dataset_specs))
        parse_dataset_specs(self.raw_dataset_specs, require_all_datasets=False)
        object.__setattr__(self, "request_parallelism", tuple(self.request_parallelism))
        levels = self.request_parallelism
        if not levels or any(type(level) is not int or level <= 0 for level in levels) or list(levels) != sorted(set(levels)):
            raise ValueError("release request_parallelism must be increasing positive integers")
        if type(self.force_output_length) is not bool:
            raise ValueError("release force_output_length must be a boolean")
        if self.input_tokens_target is not None and (
            type(self.input_tokens_target) is not int or self.input_tokens_target <= 0
        ):
            raise ValueError("release input_tokens_target must be a positive integer")
        for field_name in ("generator_factory", "cache_method", "model_revision"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"release {field_name} must be non-empty")
        if self.model_revision == "unresolved":
            raise ValueError("release model_revision must be a resolved revision")
        if type(self.limit_per_dataset) is not int or self.limit_per_dataset <= 0:
            raise ValueError("release limit_per_dataset must be a positive integer")
        if type(self.warmups) is not int or self.warmups < 0:
            raise ValueError("release warmups must be a non-negative integer")
        if self.cold_load_strategy not in COLD_LOAD_STRATEGIES:
            raise ValueError(f"release cold_load_strategy must be one of {', '.join(COLD_LOAD_STRATEGIES)}")
        validate_payload_chunk_digest(self.chunk_digest)
        if self.chunk_digest != DEFAULT_PAYLOAD_CHUNK_DIGEST and self.cold_load_sidecars is None:
            raise ValueError("release chunk_digest applies only to the parallel and layerwise strategies")
        if bool(self.kv_scale_table) != bool(self.kv_scale_table_sha256):
            raise ValueError("release kv_scale_table and kv_scale_table_sha256 go together")
        if self.kv_scale_table_sha256 and not _is_sha256_hex(self.kv_scale_table_sha256):
            raise ValueError("release kv_scale_table_sha256 must be a SHA-256 hex digest")
        if self.cold_load_readers is not None:
            if type(self.cold_load_readers) is not int or self.cold_load_readers <= 0:
                raise ValueError("release cold_load_readers must be a positive integer")
            if self.cold_load_strategy not in RELEASE_COLD_LOAD_READER_STRATEGIES:
                raise ValueError(
                    "release cold_load_readers applies only to the pipelined, parallel and layerwise strategies"
                )
        if self.cache_method not in RELEASE_GENERATOR_FACTORIES:
            raise ValueError(f"release cache_method must be one of {', '.join(RELEASE_GENERATOR_FACTORIES)}")
        if self.method_config_digest and not _is_sha256_hex(self.method_config_digest):
            raise ValueError("release method_config_digest must be a SHA-256 hex digest")
        adapter_fields = ("kv_packet_adapter_path", "kv_packet_adapter_sha256", "kv_packet_adapter_source")
        if self.cache_method == RELEASE_KV_PACKET_CACHE_METHOD:
            if self.generator_factory != RELEASE_KV_PACKET_GENERATOR_FACTORY:
                raise ValueError(f"release kv_packet generates with {RELEASE_KV_PACKET_GENERATOR_FACTORY}")
            for field_name in adapter_fields:
                value = getattr(self, field_name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"release kv_packet requires {field_name}")
            if not _is_sha256_hex(self.kv_packet_adapter_sha256):
                raise ValueError("release kv_packet_adapter_sha256 must be a SHA-256 hex digest")
            if not self.method_config_digest:
                raise ValueError("release kv_packet requires the method_config_digest its adapter produces")
        elif any(getattr(self, field_name) for field_name in adapter_fields):
            raise ValueError(f"release {self.cache_method} takes no KV Packet adapter")
        checkpoint_fields = ("attuner_checkpoint", "attuner_checkpoint_sha256")
        if self.cache_method == RELEASE_ATTUNER_CACHE_METHOD:
            if self.generator_factory != RELEASE_ATTUNER_GENERATOR_FACTORY:
                raise ValueError(f"release attuner generates with {RELEASE_ATTUNER_GENERATOR_FACTORY}")
            for field_name in checkpoint_fields:
                value = getattr(self, field_name)
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"release attuner requires {field_name}")
            if not _is_sha256_hex(self.attuner_checkpoint_sha256):
                raise ValueError("release attuner_checkpoint_sha256 must be a SHA-256 hex digest")
            if not self.method_config_digest:
                raise ValueError("release attuner requires the method_config_digest its adapter produces")
        elif any(getattr(self, field_name) for field_name in checkpoint_fields):
            raise ValueError(f"release {self.cache_method} serves no Attuner checkpoint")
        if self.recomputes_selectively:
            factory = RELEASE_SELECTIVE_RECOMPUTE_GENERATOR_FACTORIES[self.cache_method]
            if self.generator_factory != factory:
                raise ValueError(f"release {self.cache_method} generates with {factory}")
            digest = compute_method_config_digest(selective_recompute_method_config(self.cache_method))
            if self.method_config_digest not in ("", digest):
                raise ValueError(f"release {self.cache_method} artifacts carry method_config_digest {digest}")
            object.__setattr__(self, "method_config_digest", digest)

    @classmethod
    def further_arm(cls, first: "VLLMReleaseBenchmarkConfig", arm: Mapping[str, str]) -> "VLLMReleaseBenchmarkConfig":
        """``first``'s run with another cache method, from the fields that method declares."""

        unknown = sorted(set(arm) - set(RELEASE_ARM_FIELDS))
        if unknown or arm.get("cache_method") not in RELEASE_GENERATOR_FACTORIES:
            raise ValueError(f"a further release arm names a cache_method and only {', '.join(RELEASE_ARM_FIELDS)}")
        blank = {field_name: "" for field_name in RELEASE_ARM_FIELDS}
        return replace(first, **{**blank, "generator_factory": RELEASE_GENERATOR_FACTORIES[arm["cache_method"]], **arm})

    def arm_record(self) -> dict[str, str]:
        """The method-specific fields ``further_arm`` takes."""

        return {field_name: value for field_name in RELEASE_ARM_FIELDS if (value := getattr(self, field_name))}

    @property
    def recomputes_selectively(self) -> bool:
        return self.cache_method in RELEASE_SELECTIVE_RECOMPUTE_GENERATOR_FACTORIES

    @property
    def handoff_layout(self) -> KVLayout:
        """The layout of generated payloads: bf16, or one byte per number with a scale table."""

        layout = layout_for_model(SERVED_MODEL_NAME, dtype=RELEASE_HANDOFF_DTYPE)
        if not self.kv_scale_table:
            return layout
        return layout_for_model(
            SERVED_MODEL_NAME,
            dtype=SCALED_INT8_DTYPE,
            layout_version=f"{layout.layout_version}+int8:{self.kv_scale_table_sha256}",
        )

    @property
    def scale_table_env(self) -> dict[str, str]:
        return {KV_SCALE_TABLE_ENV: _cluster_file_path(self.kv_scale_table)} if self.kv_scale_table else {}

    @property
    def cold_load_sidecars(self) -> str | None:
        """Sidecars the release plan builds for the declared strategy, if any."""

        return RELEASE_COLD_LOAD_SIDECARS.get(self.cold_load_strategy)

    @property
    def effective_cold_load_readers(self) -> int | None:
        """Readers the declared strategy loads with, or None if it has none."""

        if self.cold_load_strategy not in RELEASE_COLD_LOAD_READER_STRATEGIES:
            return None
        return self.cold_load_readers or RELEASE_COLD_LOAD_READERS

    @property
    def cache_state(self) -> str:
        return "cold" if self.payload_residency == "cold" else "page_cache_resident"

    @property
    def levels(self) -> tuple[tuple[int, str], ...]:
        """Each concurrency level with its output-file suffix; a lone level 1 has none."""

        if self.request_parallelism == (1,):
            return ((1, ""),)
        return tuple((level, f"-c{level}") for level in self.request_parallelism)

    def extra_body(self, cache_salt: str) -> dict[str, object]:
        """Request fields every request of an arm sends."""

        body: dict[str, object] = {"cache_salt": cache_salt}
        if self.force_output_length:
            body["ignore_eos"] = True
        return body

    def to_metadata(self) -> dict[str, object]:
        metadata: dict[str, object] = {
            "raw_dataset_specs": list(self.raw_dataset_specs),
            "generator_factory": self.generator_factory,
            "cache_method": self.cache_method,
            "model_revision": self.model_revision,
            "limit_per_dataset": self.limit_per_dataset,
            "warmups": self.warmups,
            "evidence_policy": "publication",
            "measurement_scopes": list(RELEASE_MEASUREMENT_SCOPES),
            "cache_state": self.cache_state,
            "page_cache_eviction": "before_each_request" if self.payload_residency == "cold" else "none",
            "cold_load_strategy": self.cold_load_strategy,
            "cold_load_readers": self.effective_cold_load_readers,
        }
        if self.method_config_digest:
            metadata["method_config_digest"] = self.method_config_digest
        if self.cache_method == RELEASE_KV_PACKET_CACHE_METHOD:
            metadata["kv_packet_adapter"] = {
                "path": self.kv_packet_adapter_path,
                "sha256": self.kv_packet_adapter_sha256,
                "source": self.kv_packet_adapter_source,
            }
        if self.cache_method == RELEASE_ATTUNER_CACHE_METHOD:
            metadata["attuner_checkpoint"] = {
                "path": self.attuner_checkpoint,
                "merged_checkpoint_sha256": self.attuner_checkpoint_sha256,
            }
        if self.request_parallelism != (1,):
            metadata["request_parallelism"] = list(self.request_parallelism)
        if self.force_output_length:
            metadata["force_output_length"] = True
        if self.input_tokens_target is not None:
            metadata["input_tokens_target"] = self.input_tokens_target
        if self.payload_residency != "cold":
            metadata["payload_residency"] = self.payload_residency
        if self.chunk_digest != "sha256" and self.cold_load_sidecars is not None:
            metadata["chunk_digest"] = self.chunk_digest
        if self.kv_scale_table:
            metadata["kv_scale_table"] = {"path": self.kv_scale_table, "sha256": self.kv_scale_table_sha256}
        return metadata


@dataclass(frozen=True)
class VLLMSmokeBenchmarkConfig:
    """Runtime configuration for a one-node Databricks vLLM smoke run."""

    benchmark_id: str
    output_dir: Path
    max_tokens: int = QUALITY_V2_MAX_TOKENS
    timeout_seconds: float = 240.0
    import_probe_timeout_seconds: float = 180.0
    server_start_timeout_seconds: float = 480.0
    local_root: Path = DEFAULT_LOCAL_ROOT
    server_host: str = SERVER_HOST
    server_port: int = SERVER_PORT
    client_host: str = SERVER_HOST
    max_model_len: int | None = None
    max_num_seqs: int = 2
    gpu_memory_utilization: float | None = None
    benchmark_repeats: int = 1
    hardware_target: str = DEFAULT_HARDWARE_TARGET
    dataset_specs: tuple[str, ...] = ()
    package_install_spec: str | None = None
    handoff_generation: VLLMPreparedHandoffGenerationConfig | None = None
    payload_cache_max_bytes: int = 0
    release_benchmark: VLLMReleaseBenchmarkConfig | None = None
    # Further cache methods the same job serves after release_benchmark's, each with its
    # own records and gate. They share its prepared inputs and its full-prefill arm.
    further_releases: tuple[VLLMReleaseBenchmarkConfig, ...] = ()
    # Names the files of one method's pass in a job that serves several.
    release_pass: str = ""

    def __post_init__(self) -> None:
        if not self.benchmark_id:
            raise ValueError("benchmark_id must be non-empty")
        if self.output_dir is None:
            raise ValueError("output_dir must be provided")
        if self.max_tokens <= 0:
            raise ValueError("max_tokens must be positive")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.import_probe_timeout_seconds <= 0:
            raise ValueError("import_probe_timeout_seconds must be positive")
        if self.server_start_timeout_seconds <= 0:
            raise ValueError("server_start_timeout_seconds must be positive")
        if self.local_root is None:
            raise ValueError("local_root must be provided")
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
        if not isinstance(self.hardware_target, str) or not self.hardware_target.strip():
            raise ValueError("hardware_target must be non-empty")
        validate_v1_hardware_target(self.hardware_target)
        if isinstance(self.payload_cache_max_bytes, bool) or not isinstance(self.payload_cache_max_bytes, int):
            raise TypeError("payload_cache_max_bytes must be a non-negative integer")
        if self.payload_cache_max_bytes < 0:
            raise ValueError("payload_cache_max_bytes must be a non-negative integer")
        object.__setattr__(self, "dataset_specs", tuple(self.dataset_specs))
        if self.dataset_specs:
            parse_dataset_specs(self.dataset_specs)
        if self.package_install_spec is not None and not self.package_install_spec.strip():
            raise ValueError("package_install_spec must be non-empty when provided")
        if self.handoff_generation is not None:
            if not isinstance(self.handoff_generation, VLLMPreparedHandoffGenerationConfig):
                raise TypeError("handoff_generation must be a VLLMPreparedHandoffGenerationConfig")
            if not self.dataset_specs:
                raise ValueError("benchmark_handoff_generator_factory requires prepared dataset specs")
        if self.release_benchmark is not None:
            if not isinstance(self.release_benchmark, VLLMReleaseBenchmarkConfig):
                raise TypeError("release_benchmark must be a VLLMReleaseBenchmarkConfig")
            if self.dataset_specs or self.handoff_generation is not None:
                raise ValueError(
                    "release benchmarks prepare raw datasets and generate handoffs through "
                    "their plan; do not combine them with prepared dataset specs"
                )
            if self.payload_cache_max_bytes:
                raise ValueError(
                    "release benchmarks attest cold payload reads and require the "
                    "provider payload cache to be disabled"
                )
            if self.max_num_seqs < max(self.release_benchmark.request_parallelism):
                raise ValueError("max_num_seqs must cover the highest release request_parallelism level")
        object.__setattr__(self, "further_releases", tuple(self.further_releases))
        if self.further_releases:
            validate_further_releases(self.release_benchmark, self.further_releases)

    def release_pass_config(self, release: VLLMReleaseBenchmarkConfig) -> "VLLMSmokeBenchmarkConfig":
        """This job's configuration for one method's pass."""

        return replace(self, release_benchmark=release, further_releases=(), release_pass=release.cache_method)

    @property
    def release_pass_suffix(self) -> str:
        return f"-{self.release_pass}" if self.release_pass else ""

    @staticmethod
    def release_level_path(path: Path, suffix: str) -> Path:
        """``path`` for the concurrency level whose files carry ``suffix``."""

        return path.with_name(f"{path.stem}{suffix}{path.suffix}") if suffix else path

    @property
    def local_dir(self) -> Path:
        return self.local_root / f"cachet-vllm-smoke-{self.benchmark_id}"

    @property
    def hf_cache_dir(self) -> Path:
        return self.local_root / "hf-cache"

    @property
    def server_base_url(self) -> str:
        return f"http://{self.client_host}:{self.server_port}"

    @property
    def venv_dir(self) -> Path:
        return self.local_dir / "vllm-venv"

    @property
    def venv_python(self) -> Path:
        return self.venv_dir / "bin" / "python"

    @property
    def server_log_path(self) -> Path:
        return self.local_dir / "vllm-server.log"

    @property
    def server_log_copy_path(self) -> Path:
        return self.output_dir / "vllm-server.log"

    @property
    def benchmark_output_path(self) -> Path:
        return self.output_dir / "v1-benchmark.json"

    @property
    def prompt_token_budget_path(self) -> Path:
        return self.output_dir / "prompt-token-budget.json"

    @property
    def prompt_token_budget_input_path(self) -> Path:
        return self.local_dir / "prompt-token-budget-input.jsonl"

    @property
    def metadata_path(self) -> Path:
        return self.output_dir / "metadata.json"

    @property
    def import_probe_path(self) -> Path:
        return self.output_dir / "vllm-import-probe.json"

    @property
    def prepared_handoff_coverage_path(self) -> Path:
        return self.output_dir / "prepared-handoff-coverage.json"

    @property
    def prepared_handoff_generation_path(self) -> Path:
        return self.output_dir / "prepared-handoff-generation.json"

    @property
    def uses_prepared_datasets(self) -> bool:
        return bool(self.dataset_specs)

    @property
    def release_plan_path(self) -> Path:
        return self.output_dir / "release-benchmark-plan.json"

    @property
    def release_plan_execution_path(self) -> Path:
        return self.output_dir / "release-plan-execution.json"

    @property
    def release_evidence_gate_path(self) -> Path:
        return self.output_dir / "v1-evidence-gate.json"

    @property
    def release_prepared_dir(self) -> Path:
        return self.local_dir / "prepared"

    def release_prepared_jsonl_path(self, dataset: str) -> Path:
        return self.release_prepared_dir / f"{dataset}.jsonl"

    @property
    def release_handoff_dir(self) -> Path:
        # Local disk keeps cache-arm payload reads honest once the page cache is evicted.
        return self.local_dir / f"handoffs{self.release_pass_suffix}"

    def release_telemetry_path(self, arm_id: str, suffix: str = "") -> Path:
        return self.local_dir / f"vllm-telemetry-{arm_id}{suffix}.jsonl"

    def release_server_log_path(self, arm_id: str, suffix: str = "") -> Path:
        return self.local_dir / f"vllm-server-{arm_id}{suffix}.log"

    def release_prompt_token_budget_path(self, dataset: str) -> Path:
        return self.output_dir / f"prompt-token-budget-{dataset}.json"


def run_vllm_smoke_benchmark(config: VLLMSmokeBenchmarkConfig) -> None:
    """Create an isolated vLLM env, start Qwen3, and run the V1 smoke suite."""

    if config.release_benchmark is not None:
        validate_gpu_fingerprint_for_hardware_target(gpu_hardware_fingerprint(), config.hardware_target)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.local_dir.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(config.hf_cache_dir)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    metadata = build_metadata(config)
    write_json(config.metadata_path, metadata)

    create_venv(config.venv_dir)
    install_vllm(config.venv_python)
    install_document_kv_package(config.venv_python, document_kv_package_install_spec(config))
    metadata.update(installed_versions(config.venv_python))
    metadata["cuda_wheel_env_paths"] = cuda_wheel_env_paths(config)
    write_json(config.metadata_path, metadata)
    probe_vllm_import(
        config.venv_python,
        config.import_probe_path,
        timeout_seconds=config.import_probe_timeout_seconds,
        env=server_env(config),
    )
    if config.release_benchmark is not None:
        run_vllm_release_benchmark(config, metadata)
        return

    dataset_paths = benchmark_dataset_paths(config)
    dataset_paths = prepare_generated_benchmark_handoffs(config, dataset_paths)
    validate_prepared_benchmark_handoffs(config, dataset_paths)
    cache_arm = prepared_benchmark_cache_arm(config, dataset_paths)
    metadata["benchmark_cache_arm"] = None if cache_arm is None else benchmark_arm_spec(cache_arm)
    validate_prompt_token_budget(config, dataset_paths)
    metadata["vllm_server_local_log"] = str(config.server_log_path)
    metadata["vllm_server_log"] = str(config.server_log_copy_path)
    metadata["prompt_token_budget_path"] = str(config.prompt_token_budget_path)
    if config.uses_prepared_datasets:
        metadata["prepared_handoff_coverage_path"] = str(config.prepared_handoff_coverage_path)
    if config.handoff_generation is not None:
        metadata["prepared_handoff_generation_path"] = str(config.prepared_handoff_generation_path)
    write_json(config.metadata_path, metadata)

    server = start_vllm_server(config, config.venv_python, config.server_log_path)
    try:
        wait_for_server(server, config.server_log_path, config, timeout_seconds=config.server_start_timeout_seconds)
        copy_file_if_exists(config.server_log_path, config.server_log_copy_path)
        run_benchmark_runner(config, dataset_paths, cache_arm)
    finally:
        terminate_process(server)
        copy_file_if_exists(config.server_log_path, config.server_log_copy_path)


def validate_further_releases(
    first: VLLMReleaseBenchmarkConfig | None,
    further: tuple[VLLMReleaseBenchmarkConfig, ...],
) -> None:
    """Check that one job can serve ``further``'s cache methods after ``first``'s."""

    if first is None:
        raise ValueError("further_releases need a release_benchmark")
    releases = (first, *further)
    methods = [release.cache_method for release in releases]
    if len(set(methods)) != len(methods):
        raise ValueError("a release job serves each cache method once")
    shared = {field_name: getattr(first, field_name) for field_name in RELEASE_ARM_FIELDS} | {"generator_factory": first.generator_factory}
    if any(replace(release, **shared) != first for release in further):
        raise ValueError("further releases may differ from the first only in their cache method's fields")
    generated_by = methods[0]
    for method in methods[1:]:
        if method not in VANILLA_PAYLOAD_METHODS:
            generated_by = method
        elif generated_by != RELEASE_CACHE_METHOD:
            raise ValueError(
                f"{method} reuses the payloads {RELEASE_CACHE_METHOD} generates, so it must follow "
                f"{RELEASE_CACHE_METHOD} before any method with payloads of its own"
            )


def run_vllm_release_benchmark(
    config: VLLMSmokeBenchmarkConfig,
    metadata: dict[str, object],
) -> tuple[BenchmarkCommandResult, ...]:
    """Execute the publication release benchmark plan in the installed vLLM env.

    With ``further_releases``, each cache method gets its own pass: its own plan, records,
    telemetry, and gate, in files that carry the method's name. The full-prefill arm runs
    once per concurrency level, in the first pass, and every pass merges that record.
    Methods that store Vanilla KV's payloads reuse the first pass's files; any other pass
    generates its own after the earlier ones' are deleted, so a node holds one set.
    """

    if not config.further_releases:
        return _run_release_pass(config, metadata, first=None)
    first = payloads = config.release_pass_config(localized_release(config, _required_release(config)))
    results = list(_run_release_pass(first, metadata, first=None))
    metadata["release_passes"] = [first.release_pass]
    for release in config.further_releases:
        current = config.release_pass_config(localized_release(config, release))
        if release.cache_method not in VANILLA_PAYLOAD_METHODS:
            for earlier in config.local_dir.glob("handoffs-*"):
                shutil.rmtree(earlier)
            payloads = current
        pass_metadata = {key: value for key, value in metadata.items() if not key.startswith("release_")}
        results.extend(_run_release_pass(current, pass_metadata, first=first, payloads=payloads))
        metadata["release_passes"] = [*cast(list[str], metadata["release_passes"]), current.release_pass]
        write_json(config.metadata_path, metadata)
    return tuple(results)


def localized_release(config: VLLMSmokeBenchmarkConfig, release: VLLMReleaseBenchmarkConfig) -> VLLMReleaseBenchmarkConfig:
    """Copy a merged checkpoint on a mounted Volume to local disk once; vLLM and the verifier each read all of it."""

    source = _cluster_file_path(release.attuner_checkpoint)
    if not source.startswith(("/Volumes/", "/dbfs/")):
        return release
    target = config.local_root / "attuner-checkpoints" / release.attuner_checkpoint_sha256
    if not target.is_dir():
        partial = target.with_name(f"{target.name}.partial")
        shutil.rmtree(partial, ignore_errors=True)
        shutil.copytree(source, partial)
        partial.rename(target)
    return replace(release, attuner_checkpoint=str(target))


def _later_pass_plan(
    plan: BenchmarkJobPlan,
    config: VLLMSmokeBenchmarkConfig,
    first: VLLMSmokeBenchmarkConfig,
    payloads: VLLMSmokeBenchmarkConfig,
    *,
    level_suffix: str,
) -> BenchmarkJobPlan:
    """One further method's plan: no preparation or full-prefill arm of its own, and handoffs
    derived from the ``payloads`` pass if it stores Vanilla KV's bytes."""

    release = _required_release(config)
    derives = release.cache_method in VANILLA_PAYLOAD_METHODS
    commands: list[BenchmarkCommand] = []
    for command in plan.preparation_commands:
        dataset = _release_generate_command_dataset(command.name)
        if command.name.startswith("prepare-") or (derives and command.name.endswith("-cold-load-sidecars")):
            continue
        commands.append(command if dataset is None or not derives else _derive_handoffs_command(config, payloads, dataset))
    baseline = f"v1-benchmark{{}}.{BASELINE_PREFILL_ARM}.json"
    own, shared = (
        str(config.output_dir / baseline.format(f"{pass_config.release_pass_suffix}{level_suffix}")) for pass_config in (config, first)
    )
    merge = plan.benchmark_command
    if merge.argv.count(own) != 1:
        raise RuntimeError("the release merge command does not name its full-prefill record")
    return replace(
        plan,
        preparation_commands=tuple(commands),
        arm_benchmark_commands=tuple(
            command for command in plan.arm_benchmark_commands if command.name != f"{ISOLATED_ARM_COMMAND_PREFIX}{BASELINE_PREFILL_ARM}"
        ),
        benchmark_command=replace(merge, argv=tuple(shared if item == own else item for item in merge.argv)),
    )


def _derive_handoffs_command(config: VLLMSmokeBenchmarkConfig, payloads: VLLMSmokeBenchmarkConfig, dataset: str) -> BenchmarkCommand:
    options = {
        "--cache-method": _required_release(config).cache_method,
        "--dataset": dataset,
        "--input-jsonl": config.release_prepared_jsonl_path(dataset),
        "--source-manifest-json": payloads.release_handoff_dir / f"{dataset}-manifest.json",
        "--output-dir": config.release_handoff_dir,
        "--output-manifest-json": config.release_handoff_dir / f"{dataset}-manifest.json",
        "--artifact-identity-output-json": config.release_handoff_dir / f"{dataset}-artifact-identity.json",
    }
    argv = [str(config.venv_python), "-m", "document_kv_cache.benchmark_handoff_derivation"]
    return BenchmarkCommand(name=f"derive-{dataset}-handoffs", argv=(*argv, *(str(part) for option in options.items() for part in option)))


def _run_release_pass(
    config: VLLMSmokeBenchmarkConfig,
    metadata: dict[str, object],
    *,
    first: VLLMSmokeBenchmarkConfig | None,
    payloads: VLLMSmokeBenchmarkConfig | None = None,
) -> tuple[BenchmarkCommandResult, ...]:
    """Run one cache method's release.

    ``first`` is the pass whose inputs and full-prefill records it shares, and ``payloads``
    the one that generated the payload files on the node.
    """

    release = _required_release(config)
    hardware_fingerprint = gpu_hardware_fingerprint()
    validate_gpu_fingerprint_for_hardware_target(hardware_fingerprint, config.hardware_target)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    config.local_dir.mkdir(parents=True, exist_ok=True)
    levels = [_ReleaseLevel.of(config, level, f"{config.release_pass_suffix}{suffix}") for level, suffix in release.levels]
    metadata.update(
        {
            "release_benchmark": release.to_metadata(),
            "release_plan_path": str(levels[0].plan_path),
            "release_plan_execution_path": str(levels[0].plan_execution_path),
            "release_benchmark_output_path": str(levels[0].benchmark_output_path),
            "release_evidence_gate_path": str(levels[0].evidence_gate_path),
        }
    )
    if len(levels) > 1:
        metadata["release_levels"] = [level.to_metadata() for level in levels]
    write_json(config.release_level_path(config.metadata_path, config.release_pass_suffix), metadata)
    results: list[BenchmarkCommandResult] = []
    for index, level in enumerate(levels):
        plan_config = build_release_benchmark_plan_config(
            config,
            engine_version=str(metadata["vllm_version_installed"]),
            generator_version=str(metadata["transformers_version_installed"]),
            package_revisions=(
                f"cachet-kv={metadata['document_kv_cache_version_installed']}",
                f"vllm={metadata['vllm_version_installed']}",
                f"transformers={metadata['transformers_version_installed']}",
                f"torch={metadata['torch_version_installed']}",
            ),
            hardware_fingerprint=hardware_fingerprint,
            runtime_id=f"{config.benchmark_id}:{uuid.uuid4().hex}",
            runtime_version=_release_runtime_version(),
            serving_platform="databricks" if os.environ.get("DATABRICKS_RUNTIME_VERSION") else "local",
            request_parallelism=level.request_parallelism,
            suffix=level.suffix,
        )
        plan = build_v1_benchmark_plan(plan_config)
        if first is not None:
            plan = _later_pass_plan(plan, config, first, payloads or first, level_suffix=release.levels[index][1])
        if index:
            # Later levels serve the handoffs the first level prepared and generated.
            plan = replace(plan, preparation_commands=())
        write_benchmark_job_plan_json(plan, level.plan_path)
        payload = level.plan_path.read_bytes()
        level_results = execute_benchmark_job_plan(
            json.loads(payload.decode("utf-8")),
            command_context=release_command_context(config, suffix=level.suffix),
            env={**server_env(config), **release_generator_env(config)},
        )
        write_benchmark_command_results_json(
            level_results,
            level.plan_execution_path,
            plan_source=benchmark_plan_source_payload_to_record(str(level.plan_path), level.plan_path, payload),
        )
        results.extend(level_results)
        _require_release_level_passed(release, config, level_results, level)
    return tuple(results)


@dataclass(frozen=True, slots=True)
class _ReleaseLevel:
    """One release concurrency level and the files its plan writes."""

    request_parallelism: int
    suffix: str
    plan_path: Path
    plan_execution_path: Path
    benchmark_output_path: Path
    evidence_gate_path: Path

    @classmethod
    def of(cls, config: VLLMSmokeBenchmarkConfig, request_parallelism: int, suffix: str) -> "_ReleaseLevel":
        return cls(
            request_parallelism=request_parallelism,
            suffix=suffix,
            plan_path=config.release_level_path(config.release_plan_path, suffix),
            plan_execution_path=config.release_level_path(config.release_plan_execution_path, suffix),
            benchmark_output_path=config.release_level_path(config.benchmark_output_path, suffix),
            evidence_gate_path=config.release_level_path(config.release_evidence_gate_path, suffix),
        )

    def to_metadata(self) -> dict[str, object]:
        return {
            "request_parallelism": self.request_parallelism,
            "plan_path": str(self.plan_path),
            "plan_execution_path": str(self.plan_execution_path),
            "benchmark_output_path": str(self.benchmark_output_path),
            "evidence_gate_path": str(self.evidence_gate_path),
        }


def _require_release_level_passed(
    release: VLLMReleaseBenchmarkConfig,
    config: VLLMSmokeBenchmarkConfig,
    results: tuple[BenchmarkCommandResult, ...],
    level: _ReleaseLevel,
) -> None:
    """Fail unless one concurrency level's commands, evidence gate, and cold loads all passed."""

    failed = next((result for result in results if not result.ok), None)
    if failed is not None:
        detail = failed.error or f"return code {failed.returncode}"
        raise RuntimeError(
            f"release benchmark command {failed.name!r} failed: {detail}; "
            f"see {level.plan_execution_path}"
        )
    gate = json.loads(level.evidence_gate_path.read_text(encoding="utf-8"))
    if gate.get("ok") is not True:
        issues = gate.get("issues") or []
        raise RuntimeError(
            f"release benchmark evidence gate failed with {len(issues)} issue(s): "
            f"{'; '.join(str(issue) for issue in issues[:5])}; see {level.evidence_gate_path}"
        )
    telemetry_path = config.release_telemetry_path(CACHE_REUSE_ARM, level.suffix)
    strategy_issues = release_cold_load_strategy_issues(release, telemetry_path)
    if strategy_issues:
        raise RuntimeError(
            f"release benchmark declared the {release.cold_load_strategy} cold-load strategy, but "
            f"{len(strategy_issues)} cache load(s) did not use it: {'; '.join(strategy_issues[:5])}; "
            f"see {telemetry_path}"
        )
    recompute_issues = release_recompute_issues(release, telemetry_path)
    if recompute_issues:
        raise RuntimeError(
            f"release benchmark serves {release.cache_method}, but {len(recompute_issues)} cache request(s) did not "
            f"recompute their tokens as it defines: {'; '.join(recompute_issues[:5])}; see {telemetry_path}"
        )


def build_release_benchmark_plan_config(
    config: VLLMSmokeBenchmarkConfig,
    *,
    engine_version: str,
    generator_version: str,
    package_revisions: tuple[str, ...],
    hardware_fingerprint: str,
    runtime_id: str,
    runtime_version: str,
    serving_platform: str,
    request_parallelism: int = 1,
    suffix: str = "",
) -> BenchmarkPlanConfig:
    """Return the V1 plan whose provenance matches the generated artifacts.

    ``request_parallelism`` and ``suffix`` select one of the release's concurrency
    levels and the suffix its output files carry.
    """

    release = _required_release(config)
    layout = release.handoff_layout
    cache_arm = release_cache_arm(release)
    raw_paths = parse_dataset_specs(release.raw_dataset_specs, require_all_datasets=False)
    dataset_paths = tuple(
        BenchmarkDatasetPath(
            dataset=dataset,
            raw_jsonl=str(raw_path),
            prepared_jsonl=str(config.release_prepared_jsonl_path(dataset)),
            handoff_manifest_json=str(config.release_handoff_dir / f"{dataset}-manifest.json"),
            handoff_jsonl=str(config.release_prepared_dir / f"{dataset}{config.release_pass_suffix}.handoffs.jsonl"),
        )
        for dataset, raw_path in raw_paths.items()
    )
    return BenchmarkPlanConfig(
        suite_id=config.benchmark_id,
        dataset_paths=dataset_paths,
        require_all_v1_datasets=set(raw_paths) == set(SMOKE_DATASETS),
        base_url=config.server_base_url,
        cache_base_url=config.server_base_url,
        benchmark_output_json=str(config.release_level_path(config.benchmark_output_path, suffix)),
        model_id=SERVED_MODEL_NAME,
        canonical_model_id=SERVED_MODEL_NAME,
        hardware_target=config.hardware_target,
        python_executable=str(config.venv_python),
        limit_per_dataset=release.limit_per_dataset,
        max_tokens=config.max_tokens,
        repeats=config.benchmark_repeats,
        request_parallelism=request_parallelism,
        interleave_examples=release.request_parallelism != (1,) or config.benchmark_repeats > 1,
        warmups=release.warmups,
        evict_page_cache_before_requests=release.payload_residency == "cold",
        warm_page_cache_before_requests=release.payload_residency == "resident",
        timeout_seconds=config.timeout_seconds,
        server_usage=True,
        prefix_cache_salt_mode=PREPARED_PREFIX_CACHE_SALT_MODE,
        baseline_extra_body_json=json.dumps(release.extra_body(BASELINE_PREFIX_CACHE_SALT), sort_keys=True),
        cache_extra_body_json=json.dumps(release.extra_body(CACHE_PREFIX_CACHE_SALT), sort_keys=True),
        evidence_policy="publication",
        evidence_gate_output_json=str(config.release_level_path(config.release_evidence_gate_path, suffix)),
        measurement_scopes=RELEASE_MEASUREMENT_SCOPES,
        input_tokens_target=release.input_tokens_target,
        cache_state_attestation_jsons=(str(config.release_telemetry_path(CACHE_REUSE_ARM, suffix)),),
        benchmark_arm_specs_json=tuple(
            json.dumps(benchmark_arm_spec(arm), sort_keys=True)
            for arm in (baseline_prefill_arm(), cache_arm)
        ),
        isolated_arm_jobs=True,
        model_revision=release.model_revision,
        tokenizer_id=HF_MODEL_ID,
        tokenizer_revision=release.model_revision,
        engine_id="vllm",
        engine_version=engine_version,
        package_revisions=package_revisions,
        hardware_fingerprint=hardware_fingerprint,
        runtime_id=runtime_id,
        runtime_version=runtime_version,
        storage_identity=f"local-disk:{config.local_root}",
        cache_state=release.cache_state,
        serving_platform=serving_platform,
        model_dtype=RELEASE_HANDOFF_DTYPE,
        runtime_kv_dtype=layout.dtype,
        layout_version=layout.layout_version,
        payload_axis_order=kv_payload_axis_order_from_value(layout.payload_axis_order).value,
        block_size=layout.block_size,
        key_position_encoding="pre_rope",
        rope_theta=QWEN3_4B_ROPE_THETA,
        rope_rotary_dim=QWEN3_4B_ROPE_ROTARY_DIM,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
        benchmark_handoff_generator_factory=release.generator_factory,
        benchmark_handoff_output_dir=str(config.release_handoff_dir),
        benchmark_handoff_dtype=layout.dtype,
        benchmark_handoff_cache_method=release.cache_method,
        benchmark_handoff_segment_per_document=True,
        benchmark_handoff_payload_chunk_checksums=True,
        benchmark_handoff_payload_chunk_digest=release.chunk_digest,
        benchmark_handoff_cold_load_sidecars=release.cold_load_sidecars,
        benchmark_handoff_generator_version=generator_version,
    )


def release_cache_arm(release: VLLMReleaseBenchmarkConfig) -> BenchmarkArm:
    """Return the release cache arm, which declares the configuration its artifacts carry."""

    return method_benchmark_arm(
        release.cache_method,
        arm_id=CACHE_REUSE_ARM,
        method_config_digest=release.method_config_digest,
    )


def release_generator_env(config: VLLMSmokeBenchmarkConfig) -> dict[str, str]:
    """Pin the Transformers generator to the revision vLLM serves, KV Packet to its adapter,
    and Attuner to its merged checkpoint."""

    release = _required_release(config)
    env = {
        "CACHET_TRANSFORMERS_MODEL_ID": HF_MODEL_ID,
        "CACHET_TRANSFORMERS_MODEL_REVISION": release.model_revision,
        "CACHET_TRANSFORMERS_TOKENIZER_ID": HF_MODEL_ID,
        "CACHET_TRANSFORMERS_TOKENIZER_REVISION": release.model_revision,
        "CACHET_TRANSFORMERS_DEVICE": "cuda",
        "CACHET_TRANSFORMERS_TORCH_DTYPE": RELEASE_HANDOFF_DTYPE,
        **release.scale_table_env,
    }
    if release.cache_method == RELEASE_KV_PACKET_CACHE_METHOD:
        env.update(
            {
                CACHET_KV_PACKET_ADAPTER_PATH_ENV: _cluster_file_path(release.kv_packet_adapter_path),
                CACHET_KV_PACKET_ADAPTER_SHA256_ENV: release.kv_packet_adapter_sha256,
                CACHET_KV_PACKET_ADAPTER_SOURCE_ENV: release.kv_packet_adapter_source,
            }
        )
    if release.cache_method == RELEASE_ATTUNER_CACHE_METHOD:
        env.update(
            {
                CACHET_ATTUNER_CHECKPOINT_ENV: _cluster_file_path(release.attuner_checkpoint),
                CACHET_ATTUNER_CHECKPOINT_SHA256_ENV: release.attuner_checkpoint_sha256,
            }
        )
    return env


def require_release_artifact_method_config(config: VLLMSmokeBenchmarkConfig, dataset: str) -> None:
    """Fail right after generation if a dataset's artifacts do not carry the arm's configuration.

    The publication gate checks the same field after both arms have run.
    """

    release = _required_release(config)
    path = config.release_handoff_dir / f"{dataset}-artifact-identity.json"
    if not path.is_file():
        return
    record = json.loads(path.read_text(encoding="utf-8"))
    generated = record.get("method_config_digest") if isinstance(record, Mapping) else None
    declared = release_cache_arm(release).method_config_digest
    if generated != declared:
        raise ValueError(
            f"{dataset} artifacts carry method_config_digest {generated!r}, but the release "
            f"{release.cache_method} arm declares {declared!r}"
        )


def release_command_context(config: VLLMSmokeBenchmarkConfig, *, suffix: str = "") -> BenchmarkCommandContext:
    """Check each dataset's prompt budget before its handoffs are generated and their
    method configuration after, and serve each isolated arm from its own vLLM process
    for the length of its runner, logging to files that carry the level's ``suffix``."""

    @contextmanager
    def command_context(name: str) -> Iterator[None]:
        generated_dataset = _release_generate_command_dataset(name)
        if generated_dataset is not None:
            validate_prompt_token_budget(
                config,
                {generated_dataset: config.release_prepared_jsonl_path(generated_dataset)},
                record_path=config.release_prompt_token_budget_path(generated_dataset),
            )
        if not name.startswith(ISOLATED_ARM_COMMAND_PREFIX):
            yield
            written_dataset = generated_dataset or _release_derive_command_dataset(name)
            if written_dataset is not None:
                require_release_artifact_method_config(config, written_dataset)
            return
        arm_id = name.removeprefix(ISOLATED_ARM_COMMAND_PREFIX)
        log_path = config.release_server_log_path(arm_id, suffix)
        telemetry_path = config.release_telemetry_path(arm_id, suffix)
        telemetry_path.unlink(missing_ok=True)
        wait_for_port_release(config)
        served_checkpoint = release_served_checkpoint(config, arm_id)
        if served_checkpoint is not None:
            verify_reader_adapter_checkpoint(
                served_checkpoint,
                expected_sha256=_required_release(config).attuner_checkpoint_sha256,
            )
        server = start_vllm_server(
            config,
            config.venv_python,
            log_path,
            telemetry_jsonl=telemetry_path,
            served_checkpoint=served_checkpoint,
        )
        try:
            wait_for_server(server, log_path, config, timeout_seconds=config.server_start_timeout_seconds)
            yield
        finally:
            terminate_process(server)
            copy_file_if_exists(log_path, config.output_dir / log_path.name)
            copy_file_if_exists(telemetry_path, config.output_dir / telemetry_path.name)

    return command_context


def release_served_checkpoint(config: VLLMSmokeBenchmarkConfig, arm_id: str) -> str | None:
    """The merged checkpoint directory an Attuner release serves for its cache arm, else None."""

    release = config.release_benchmark
    if release is None or release.cache_method != RELEASE_ATTUNER_CACHE_METHOD or arm_id != CACHE_REUSE_ARM:
        return None
    return _cluster_file_path(release.attuner_checkpoint)


def gpu_hardware_fingerprint() -> str:
    """Describe the visible NVIDIA GPUs for resolved benchmark provenance."""

    completed = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    gpus = [line.strip() for line in completed.stdout.splitlines() if line.strip()]
    if not gpus:
        raise RuntimeError("nvidia-smi reported no GPUs")
    return "nvidia:" + ";".join(gpus)


def _release_runtime_version() -> str:
    databricks_runtime = os.environ.get("DATABRICKS_RUNTIME_VERSION")
    if databricks_runtime:
        return f"databricks-runtime-{databricks_runtime}"
    return f"python-{platform.python_version()}"


def _release_derive_command_dataset(name: str) -> str | None:
    return next((dataset for dataset in SMOKE_DATASETS if name == f"derive-{dataset}-handoffs"), None)


def _release_generate_command_dataset(name: str) -> str | None:
    for dataset in SMOKE_DATASETS:
        if name == f"generate-{dataset}-handoff-bundles":
            return dataset
    return None


def _required_release(config: VLLMSmokeBenchmarkConfig) -> VLLMReleaseBenchmarkConfig:
    if config.release_benchmark is None:
        raise ValueError("vLLM smoke config does not define a release benchmark")
    return config.release_benchmark


def build_metadata(config: VLLMSmokeBenchmarkConfig) -> dict[str, object]:
    requires_kv_transfer_params = config.uses_prepared_datasets or config.release_benchmark is not None
    return {
        "benchmark_id": config.benchmark_id,
        "hf_model_id": HF_MODEL_ID,
        "served_model_name": SERVED_MODEL_NAME,
        "vllm_version_requested": VLLM_VERSION,
        "server_bind_host": config.server_host,
        "server_client_host": config.client_host,
        "server_base_url": config.server_base_url,
        "hf_home": str(config.hf_cache_dir),
        "vllm_python": str(config.venv_python),
        "dependency_constraints": dependency_constraints(),
        "dataset_source": (
            "release_plan"
            if config.release_benchmark is not None
            else "prepared"
            if config.dataset_specs
            else "smoke"
        ),
        "dataset_specs": list(config.dataset_specs),
        "cache_runtime_prompt": False,
        "cache_prompt_text_mode": "logical",
        "prefix_cache_isolation": (
            {
                "baseline_cache_salt": BASELINE_PREFIX_CACHE_SALT,
                "cache_cache_salt": CACHE_PREFIX_CACHE_SALT,
                "cache_salt_mode": PREPARED_PREFIX_CACHE_SALT_MODE,
            }
            if requires_kv_transfer_params
            else None
        ),
        "requires_kv_transfer_params": requires_kv_transfer_params,
        "generates_prepared_handoffs": config.handoff_generation is not None,
        "benchmark_handoff_generation": (
            None if config.handoff_generation is None else config.handoff_generation.to_metadata()
        ),
        "release_benchmark": (
            None if config.release_benchmark is None else config.release_benchmark.to_metadata()
        ),
        "max_model_len": config.max_model_len,
        "max_num_seqs": config.max_num_seqs,
        "gpu_memory_utilization": config.gpu_memory_utilization,
        "benchmark_repeats": config.benchmark_repeats,
        "hardware_target": config.hardware_target,
        "document_kv_package_install_spec": document_kv_package_install_spec(config),
        "dependency_override_constraints": dependency_override_constraints(),
        "vllm_server_env_overrides": vllm_server_env_overrides(),
        "vllm_kv_transfer_config": document_kv_transfer_config_for_smoke(config),
    }


def build_vllm_native_provider_probe_record(
    transfer_config: Mapping[str, Any] | None = None,
) -> dict[str, object]:
    """Instantiate the configured vLLM connector and verify native provider wiring."""

    config = document_kv_transfer_config() if transfer_config is None else transfer_config
    if not isinstance(config, Mapping):
        raise TypeError("vLLM KV transfer config must be a mapping")
    extra_config = config.get("kv_connector_extra_config")
    if not isinstance(extra_config, Mapping):
        raise TypeError("vLLM KV transfer config kv_connector_extra_config must be a mapping")
    provider_factory = extra_config.get(DOCUMENT_KV_PROVIDER_FACTORY_CONFIG_KEY)
    if not isinstance(provider_factory, str) or not provider_factory.strip():
        raise ValueError(
            f"{DOCUMENT_KV_PROVIDER_FACTORY_CONFIG_KEY} must be a non-empty module:attribute string"
        )
    if extra_config.get("document_kv.requires_native_runtime") is not True:
        raise ValueError("document_kv.requires_native_runtime must be true")

    connector = DocumentKVConnector(vllm_config=SimpleNamespace(kv_transfer_config=config))
    provider = connector.provider
    if isinstance(provider, NoOpDocumentKVProvider):
        raise ValueError("vLLM smoke cannot run with NoOpDocumentKVProvider")
    if getattr(provider, "document_kv_native_provider", False) is not True:
        raise TypeError("vLLM smoke requires a native document KV provider")

    provider_type = f"{type(provider).__module__}.{type(provider).__qualname__}"
    connector_type = f"{type(connector).__module__}.{type(connector).__qualname__}"
    return {
        "document_kv_native_provider_ok": True,
        "document_kv_provider_factory": provider_factory,
        "document_kv_provider_type": provider_type,
        "document_kv_connector_type": connector_type,
        "document_kv_requires_native_runtime": True,
    }


def document_kv_transfer_config_for_smoke(config: VLLMSmokeBenchmarkConfig) -> dict[str, Any]:
    return document_kv_transfer_config(
        payload_cache_max_bytes=config.payload_cache_max_bytes or None,
    )


def dependency_constraints() -> list[str]:
    return list(VLLM_SERVING_ENVIRONMENT_PROFILE.dependency_constraints)


def dependency_index_args() -> list[str]:
    """Return the official indexes needed by the pinned CUDA 12.9 closure."""

    return [
        argument
        for index_url in VLLM_PACKAGE_INDEX_URLS
        for argument in ("--extra-index-url", index_url)
    ]


def dependency_override_constraints() -> list[str]:
    # OpenCV is pinned inside the serving profile; no post-install replacement is needed.
    return []


def _cluster_file_path(uri: str) -> str:
    if uri.startswith("dbfs:/"):
        return "/dbfs/" + uri.removeprefix("dbfs:/").lstrip("/")
    return uri


def _source_checkout_root() -> Path | None:
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").exists() and (parent / "src" / "document_kv_cache").exists():
            return parent
    return None


def document_kv_package_install_spec(config: VLLMSmokeBenchmarkConfig) -> str:
    """Return the package spec that must be installed into the vLLM venv."""

    if config.package_install_spec is not None:
        return _cluster_file_path(config.package_install_spec)
    env_value = os.environ.get(DOCUMENT_KV_PACKAGE_INSTALL_SPEC_ENV)
    if env_value is not None:
        if not env_value.strip():
            raise ValueError(f"{DOCUMENT_KV_PACKAGE_INSTALL_SPEC_ENV} must be non-empty when set")
        return _cluster_file_path(env_value)
    source_root = _source_checkout_root()
    if source_root is not None:
        return str(source_root)
    raise RuntimeError(
        "vLLM smoke benchmark requires a Cachet package install spec for the isolated vLLM environment; "
        f"set {DOCUMENT_KV_PACKAGE_INSTALL_SPEC_ENV} or pass --package-install-spec"
    )


def installed_versions(python_executable: Path) -> dict[str, str]:
    return {
        "vllm_version_installed": installed_package_version(python_executable, "vllm"),
        "document_kv_cache_version_installed": installed_package_version(python_executable, "cachet-kv"),
        "transformers_version_installed": installed_package_version(python_executable, "transformers"),
        "torch_version_installed": installed_package_version(python_executable, "torch"),
        "opencv_python_headless_version_installed": installed_package_version(
            python_executable,
            "opencv-python-headless",
        ),
    }


def run(argv: list[str]) -> None:
    print("+", " ".join(argv), flush=True)
    subprocess.run(argv, check=True)


def validate_prompt_token_budget(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
    *,
    record_path: Path | None = None,
) -> None:
    assert config.max_model_len is not None
    record_path = config.prompt_token_budget_path if record_path is None else record_path
    rows = build_prompt_token_budget_rows(config, dataset_paths)
    write_prompt_token_budget_jsonl(config.prompt_token_budget_input_path, rows)
    record = run_prompt_token_budget_probe(
        config.venv_python,
        config.prompt_token_budget_input_path,
        model_id=HF_MODEL_ID,
        max_model_len=config.max_model_len,
        max_tokens=config.max_tokens,
        timeout_seconds=config.import_probe_timeout_seconds,
        env=server_env(config),
    )
    write_json(record_path, record)
    if record.get("ok") is False:
        raise RuntimeError(
            f"Prompt token budget probe failed: {record.get('error') or record.get('error_type')}. "
            f"See {record_path}."
        )
    over_budget = record.get("over_budget")
    if isinstance(over_budget, list) and over_budget:
        first = over_budget[0]
        raise ValueError(
            "Prepared vLLM benchmark prompts exceed the configured context budget; "
            f"{len(over_budget)} prompt(s) are over budget, first={first!r}. "
            f"See {record_path}."
        )


def build_prompt_token_budget_rows(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
) -> tuple[dict[str, str], ...]:
    suite = load_v1_jsonl_suite(
        suite_id=config.benchmark_id,
        paths=dataset_paths,
        model_id=SERVED_MODEL_NAME,
        hardware_target=config.hardware_target,
    )
    rows = []
    for example in suite.examples:
        prompt = build_prompt_parts(example).prefill_prompt
        rows.append({"dataset": example.dataset, "example_id": example.example_id, "prompt": prompt})
    return tuple(rows)


def validate_prepared_benchmark_handoffs(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
) -> dict[str, object] | None:
    """Require prepared benchmark rows to carry loadable Cachet handoff params."""

    if not config.uses_prepared_datasets:
        return None
    record = prepared_benchmark_handoff_coverage_record(config, dataset_paths)
    write_json(config.prepared_handoff_coverage_path, record)
    if record.get("ok") is not True:
        missing = record.get("missing_kv_transfer_params")
        invalid = record.get("invalid_handoff_references")
        raise ValueError(
            "Prepared vLLM benchmark datasets must be enriched with Cachet kv_transfer_params "
            "that reference readable vLLM handoffs; "
            f"missing rows: {missing!r}; invalid handoff references: {invalid!r}. "
            f"See {config.prepared_handoff_coverage_path}."
        )
    return record


def prepared_benchmark_handoff_coverage_record(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
) -> dict[str, object]:
    suite = load_v1_jsonl_suite(
        suite_id=config.benchmark_id,
        paths=dataset_paths,
        model_id=SERVED_MODEL_NAME,
        hardware_target=config.hardware_target,
    )
    missing = tuple(
        f"{example.dataset}/{example.example_id}"
        for example in suite.examples
        if not example.kv_transfer_params
    )
    invalid = tuple(
        issue
        for example in suite.examples
        if example.kv_transfer_params
        for issue in (_prepared_handoff_reference_issue(example),)
        if issue is not None
    )
    counts_by_dataset: dict[str, int] = {}
    for example in suite.examples:
        counts_by_dataset[example.dataset] = counts_by_dataset.get(example.dataset, 0) + 1
    issues = []
    if missing:
        issues.append("prepared benchmark rows missing kv_transfer_params")
    if invalid:
        issues.append("prepared benchmark rows reference unloadable Cachet handoffs")
    return {
        "ok": not missing and not invalid,
        "required": True,
        "dataset_source": "prepared",
        "datasets": counts_by_dataset,
        "examples": len(suite.examples),
        "examples_with_kv_transfer_params": len(suite.examples) - len(missing),
        "examples_with_loadable_handoff_references": len(suite.examples) - len(missing) - len(invalid),
        "missing_kv_transfer_params": list(missing),
        "invalid_handoff_references": list(invalid),
        "issues": issues,
    }


def prepared_benchmark_cache_arm(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
) -> BenchmarkArm | None:
    """Return the registered cache arm that prepared handoffs declare, if any.

    Handoffs from registered-method generation declare their cache method, which
    the default unidentified ``document_kv_cache`` arm cannot consume.
    """

    if not config.uses_prepared_datasets:
        return None
    suite = load_v1_jsonl_suite(
        suite_id=config.benchmark_id,
        paths=dataset_paths,
        model_id=SERVED_MODEL_NAME,
        hardware_target=config.hardware_target,
    )
    methods = {example.kv_transfer_params.get(DOCUMENT_KV_CACHE_METHOD_PARAM) for example in suite.examples}
    if methods == {None}:
        return None
    if len(methods) != 1 or None in methods:
        raise ValueError(
            "Prepared vLLM benchmark handoffs must all declare the same cache method; "
            f"found {sorted(str(method) for method in methods)}"
        )
    method = methods.pop()
    digests = {_prepared_handoff_method_config_digest(example.kv_transfer_params) for example in suite.examples}
    if digests == {""}:
        # Handoffs generated without the artifact contract carry no identity;
        # this run's generation record still names the generator's config digest.
        digests = {_generated_handoff_method_config_digest(config)}
    if len(digests) != 1 or "" in digests:
        raise ValueError(
            "Prepared vLLM benchmark handoffs must all carry one artifact_identity "
            f"method_config_digest for {method!r}, or come from this run's handoff "
            f"generation; found {sorted(digests)}"
        )
    return method_benchmark_arm(method, arm_id=CACHE_REUSE_ARM, method_config_digest=digests.pop())


def _generated_handoff_method_config_digest(config: VLLMSmokeBenchmarkConfig) -> str:
    if config.handoff_generation is None or not config.prepared_handoff_generation_path.exists():
        return ""
    record = json.loads(config.prepared_handoff_generation_path.read_text(encoding="utf-8"))
    digest = record.get("method_config_digest") if isinstance(record, Mapping) else None
    return digest if isinstance(digest, str) else ""


def _prepared_handoff_method_config_digest(params: Mapping[str, Any]) -> str:
    record = params.get(DOCUMENT_KV_HANDOFF_RECORD_PARAM)
    if record is None:
        record = json.loads(local_path(str(params[DOCUMENT_KV_HANDOFF_JSON_PARAM])).read_text(encoding="utf-8"))
    handle = record.get("handle") if isinstance(record, Mapping) else None
    identity = handle.get("artifact_identity") if isinstance(handle, Mapping) else None
    digest = identity.get("method_config_digest") if isinstance(identity, Mapping) else None
    return digest if isinstance(digest, str) else ""


def benchmark_arm_spec(arm: BenchmarkArm) -> dict[str, object]:
    """Serialize an arm to the ``benchmark_runner --arm-spec-json`` record."""

    spec: dict[str, object] = {
        "arm_id": arm.arm_id,
        "uses_cache": arm.uses_cache,
        "description": arm.description,
        "requires_cachet_handoff": arm.requires_cachet_handoff,
    }
    for field_name in (
        "cache_method",
        "connector_mode",
        "variant_id",
        "implementation_kind",
        "method_version",
        "method_config_digest",
        "physical_transform_id",
        "physical_transform_version",
        "physical_transform_config_digest",
    ):
        value = getattr(arm, field_name)
        if value:
            spec[field_name] = value
    return spec


def _prepared_handoff_reference_issue(example: object) -> dict[str, object] | None:
    params = getattr(example, "kv_transfer_params", {})
    if not isinstance(params, Mapping):
        return _handoff_reference_issue(example, "kv_transfer_params must be a mapping")
    handoff_json: str | None = None
    payload_override = params.get(DOCUMENT_KV_PAYLOAD_URI_PARAM)
    try:
        handoff_record = params.get(DOCUMENT_KV_HANDOFF_RECORD_PARAM)
        if handoff_record is not None:
            record = handoff_record
            if not isinstance(record, Mapping):
                raise ValueError(f"kv_transfer_params.{DOCUMENT_KV_HANDOFF_RECORD_PARAM} must be an object")
            validate_engine_adapter_request_record(
                record,
                expected_backend=ServingBackend.VLLM,
                require_external_payload_uri=payload_override is None,
            )
        else:
            handoff_json_value = params.get(DOCUMENT_KV_HANDOFF_JSON_PARAM)
            if not isinstance(handoff_json_value, str) or not handoff_json_value:
                raise ValueError(
                    f"kv_transfer_params.{DOCUMENT_KV_HANDOFF_JSON_PARAM} must be a non-empty string"
                )
            handoff_json = handoff_json_value
            record = read_engine_adapter_request_json(
                handoff_json,
                expected_backend=ServingBackend.VLLM,
                require_external_payload_uri=payload_override is None,
            )
        request_id = params.get(DOCUMENT_KV_REQUEST_ID_PARAM)
        if record.get("request_id") != request_id:
            raise ValueError(
                f"handoff request_id {record.get('request_id')!r} does not match "
                f"kv_transfer_params.{DOCUMENT_KV_REQUEST_ID_PARAM} {request_id!r}"
            )
        payload_uri = payload_override
        if payload_uri is None:
            payload_source = record.get("payload_source")
            if not isinstance(payload_source, Mapping):
                raise ValueError("handoff payload_source must be an object")
            payload_uri = payload_source.get("uri")
        if not isinstance(payload_uri, str) or not payload_uri:
            raise ValueError("handoff payload URI must be a non-empty string")
        _validate_local_payload_uri(payload_uri)
    except Exception as exc:
        return _handoff_reference_issue(
            example,
            str(exc),
            error_type=type(exc).__name__,
            handoff_json=handoff_json,
        )
    return None


def _handoff_reference_issue(
    example: object,
    error: str,
    *,
    error_type: str = "ValueError",
    handoff_json: str | None = None,
) -> dict[str, object]:
    record: dict[str, object] = {
        "dataset": str(getattr(example, "dataset", "")),
        "example_id": str(getattr(example, "example_id", "")),
        "error_type": error_type,
        "error": error,
    }
    if handoff_json is not None:
        record["handoff_json"] = handoff_json
    return record


def write_prompt_token_budget_jsonl(path: Path, rows: tuple[dict[str, str], ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


def prepare_generated_benchmark_handoffs(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
) -> dict[str, Path]:
    """Generate and attach Cachet handoffs for prepared vLLM benchmark rows."""

    generation = config.handoff_generation
    if generation is None:
        return dataset_paths
    if config.venv_python.exists():
        generated_paths, record = _generate_prepared_benchmark_handoff_inputs_in_subprocess(
            config,
            dataset_paths,
            generation,
        )
        write_json(config.prepared_handoff_generation_path, record)
        return generated_paths
    generation.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        generated_paths, record = _generate_prepared_benchmark_handoff_inputs(config, dataset_paths, generation)
    finally:
        release_handoff_generation_resources()
    write_json(config.prepared_handoff_generation_path, record)
    return generated_paths


def _generate_prepared_benchmark_handoff_inputs_in_subprocess(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
    generation: VLLMPreparedHandoffGenerationConfig,
) -> tuple[dict[str, Path], dict[str, object]]:
    input_path = config.local_dir / "prepared-handoff-generation-worker-input.json"
    output_path = config.local_dir / "prepared-handoff-generation-worker-output.json"
    payload: dict[str, object] = {
        "benchmark_id": config.benchmark_id,
        "output_dir": str(config.output_dir),
        "dataset_paths": {dataset: str(path) for dataset, path in dataset_paths.items()},
        "handoff_generation": generation.to_metadata(),
    }
    write_json(input_path, payload)
    code = """
import json
import sys
from pathlib import Path

from document_kv_cache.vllm_smoke import (
    VLLMPreparedHandoffGenerationConfig,
    VLLMSmokeBenchmarkConfig,
    _generate_prepared_benchmark_handoff_inputs,
    release_handoff_generation_resources,
    write_json,
)

input_path = Path(sys.argv[1])
output_path = Path(sys.argv[2])
payload = json.loads(input_path.read_text(encoding="utf-8"))
generation_payload = payload["handoff_generation"]
generation = VLLMPreparedHandoffGenerationConfig(
    generator_factory=generation_payload["generator_factory"],
    output_dir=Path(generation_payload["output_dir"]),
    dtype=generation_payload["dtype"],
    align_bytes=int(generation_payload["align_bytes"]),
    timeout_seconds=float(generation_payload["timeout_seconds"]),
    require_artifact_contract=bool(generation_payload.get("require_artifact_contract", True)),
)
config = VLLMSmokeBenchmarkConfig(
    benchmark_id=payload["benchmark_id"],
    output_dir=Path(payload["output_dir"]),
)
dataset_paths = {
    dataset: Path(path)
    for dataset, path in payload["dataset_paths"].items()
}
try:
    generated_paths, record = _generate_prepared_benchmark_handoff_inputs(config, dataset_paths, generation)
finally:
    release_handoff_generation_resources()
record["generator_python"] = sys.executable
write_json(
    output_path,
    {
        "generated_paths": {dataset: str(path) for dataset, path in generated_paths.items()},
        "record": record,
    },
)
"""
    argv = [
        str(config.venv_python),
        "-c",
        code,
        str(input_path),
        str(output_path),
    ]
    print("+", " ".join([argv[0], "-c", "<prepared handoff generation>", *argv[3:]]), flush=True)
    try:
        completed = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=generation.timeout_seconds,
            env=server_env(config),
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"prepared handoff generation timed out after {generation.timeout_seconds:.1f}s; "
            f"stdout_tail={tail_text(exc.stdout)!r}; stderr_tail={tail_text(exc.stderr)!r}"
        ) from exc
    if completed.returncode != 0:
        raise RuntimeError(
            f"prepared handoff generation failed with return code {completed.returncode}; "
            f"stdout_tail={tail_text(completed.stdout)!r}; stderr_tail={tail_text(completed.stderr)!r}"
        )
    if not output_path.exists():
        raise RuntimeError(f"prepared handoff generation did not write {output_path}")
    result = json.loads(output_path.read_text(encoding="utf-8"))
    generated_paths_payload = result.get("generated_paths")
    record = result.get("record")
    if not isinstance(generated_paths_payload, dict) or not isinstance(record, dict):
        raise RuntimeError(f"prepared handoff generation wrote invalid result {output_path}")
    if record.get("ok") is not True:
        raise RuntimeError(f"prepared handoff generation worker result was not ok in {output_path}")
    if set(generated_paths_payload) != set(SMOKE_DATASETS):
        raise RuntimeError(
            "prepared handoff generation worker result must include exactly "
            f"{sorted(SMOKE_DATASETS)!r}; got {sorted(str(dataset) for dataset in generated_paths_payload)!r}"
        )
    generated_paths = {
        str(dataset): Path(str(path))
        for dataset, path in generated_paths_payload.items()
    }
    for dataset, path in generated_paths.items():
        if not str(path):
            raise RuntimeError(f"prepared handoff generation worker returned empty path for {dataset}")
        if not path.exists():
            raise RuntimeError(f"prepared handoff generation worker output for {dataset} does not exist: {path}")
    return generated_paths, record


def _generate_prepared_benchmark_handoff_inputs(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
    generation: VLLMPreparedHandoffGenerationConfig,
) -> tuple[dict[str, Path], dict[str, object]]:
    generator = load_benchmark_kv_chunk_generator(generation.generator_factory)
    layout = layout_for_model(SERVED_MODEL_NAME, dtype=generation.dtype)
    generated_paths: dict[str, Path] = {}
    dataset_records: dict[str, dict[str, object]] = {}
    for dataset in SMOKE_DATASETS:
        input_jsonl = dataset_paths[dataset]
        dataset_output_dir = generation.output_dir / dataset
        manifest_json = generation.output_dir / f"{dataset}-manifest.json"
        output_jsonl = generation.output_dir / f"{dataset}.handoffs.jsonl"
        result = generate_benchmark_handoff_bundles(
            input_jsonl,
            output_dir=dataset_output_dir,
            generator=generator,
            layout=layout,
            dataset=dataset,
            backend="vllm",
            manifest_json=manifest_json,
            align_bytes=generation.align_bytes,
            require_artifact_contract=generation.require_artifact_contract,
        )
        enriched_rows = enrich_benchmark_jsonl_with_handoffs(
            input_jsonl,
            manifest_json,
            output_jsonl,
            dataset=dataset,
            overwrite=True,
        )
        generated_paths[dataset] = output_jsonl
        dataset_records[dataset] = {
            "input_jsonl": str(input_jsonl),
            "output_jsonl": str(output_jsonl),
            "manifest_json": str(manifest_json),
            "bundle_output_dir": str(dataset_output_dir),
            "entries": len(result.manifest.entries),
            "enriched_rows": enriched_rows,
            "cache_refs": len(result.cache_refs),
            "shard_uri": result.shard_uri,
        }

    record = {
        "ok": True,
        "dataset_source": "prepared",
        "benchmark_id": config.benchmark_id,
        "generator_factory": generation.generator_factory,
        "method_config_digest": compute_method_config_digest(getattr(generator, "method_config", {})),
        "output_dir": str(generation.output_dir),
        "dtype": generation.dtype,
        "align_bytes": generation.align_bytes,
        "datasets": dataset_records,
    }
    return generated_paths, record


def release_handoff_generation_resources() -> None:
    """Release best-effort Transformers/Torch memory before vLLM starts."""

    gc.collect()
    try:
        import torch
    except ImportError:
        return
    cuda = getattr(torch, "cuda", None)
    empty_cache = getattr(cuda, "empty_cache", None)
    if callable(empty_cache):
        empty_cache()


def run_prompt_token_budget_probe(
    python_executable: Path,
    input_path: Path,
    *,
    model_id: str,
    max_model_len: int,
    max_tokens: int,
    timeout_seconds: float,
    env: dict[str, str] | None = None,
) -> dict[str, object]:
    code = """
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

model_id, input_path, max_model_len, max_tokens = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
rows = []
over_budget = []
with input_path.open("r", encoding="utf-8") as handle:
    for raw_line in handle:
        row = json.loads(raw_line)
        prompt_tokens = len(tokenizer(row["prompt"])["input_ids"])
        total_tokens = prompt_tokens + max_tokens
        measured = {
            "dataset": row["dataset"],
            "example_id": row["example_id"],
            "prompt_tokens": prompt_tokens,
            "max_tokens": max_tokens,
            "total_tokens": total_tokens,
            "max_model_len": max_model_len,
        }
        rows.append(measured)
        if total_tokens > max_model_len:
            over_budget.append(measured)
print(json.dumps({"rows": rows, "over_budget": over_budget}, sort_keys=True), flush=True)
"""
    argv = [
        str(python_executable),
        "-c",
        code,
        model_id,
        str(input_path),
        str(max_model_len),
        str(max_tokens),
    ]
    print("+", " ".join([argv[0], "-c", "<prompt token budget probe>", *argv[3:]]), flush=True)
    try:
        completed = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env or serving_process_env(),
        )
    except subprocess.TimeoutExpired as exc:
        return {
            "ok": False,
            "error_type": "TimeoutExpired",
            "error": f"prompt token budget probe timed out after {timeout_seconds:.1f}s",
            "stdout_tail": tail_text(exc.stdout),
            "stderr_tail": tail_text(exc.stderr),
            "rows": [],
            "over_budget": [],
        }
    record = last_json_object(completed.stdout)
    record.update(
        {
            "ok": completed.returncode == 0,
            "returncode": completed.returncode,
            "stdout_tail": tail_text(completed.stdout),
            "stderr_tail": tail_text(completed.stderr),
        }
    )
    if completed.returncode != 0:
        record.setdefault(
            "error",
            f"prompt token budget probe failed with return code {completed.returncode}",
        )
        record.setdefault("error_type", "CalledProcessError")
        record.setdefault("rows", [])
        record.setdefault("over_budget", [])
    return record


def run_benchmark_runner(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
    cache_arm: BenchmarkArm | None,
) -> None:
    try:
        run(build_benchmark_runner_args(config, dataset_paths, cache_arm=cache_arm))
    except subprocess.CalledProcessError as exc:
        summary = benchmark_failure_summary(config.benchmark_output_path)
        raise RuntimeError(
            f"vLLM benchmark runner failed with exit code {exc.returncode}; {summary}"
        ) from exc


def benchmark_failure_summary(output_path: Path, *, limit: int = 3) -> str:
    if not output_path.exists():
        return f"benchmark output {output_path} was not written"
    try:
        record = json.loads(output_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return f"benchmark output {output_path} could not be read: {exc}"

    measurements = record.get("measurements")
    if not isinstance(measurements, list):
        return f"benchmark output {output_path} did not include measurements"
    errors = [
        _benchmark_error_summary(measurement)
        for measurement in measurements
        if isinstance(measurement, dict) and measurement.get("error")
    ]
    if not errors:
        return f"benchmark output {output_path} did not include row errors"

    issue_count = len(errors)
    shown = "; ".join(errors[:limit])
    if issue_count > limit:
        shown = f"{shown}; ... {issue_count - limit} more"
    return f"benchmark output had {issue_count}/{len(measurements)} errored measurements: {shown}"


def _benchmark_error_summary(measurement: dict[str, object], *, max_chars: int = 400) -> str:
    dataset = measurement.get("dataset") or "unknown-dataset"
    arm_id = measurement.get("arm_id") or "unknown-arm"
    error = str(measurement.get("error") or "unknown error")
    if len(error) > max_chars:
        error = error[: max_chars - 3] + "..."
    return f"{dataset}/{arm_id}: {error}"


def create_venv(venv_dir: Path) -> None:
    if venv_python(venv_dir).exists():
        return
    try:
        run([sys.executable, "-m", "venv", str(venv_dir)])
    except subprocess.CalledProcessError:
        run([sys.executable, "-m", "pip", "install", "virtualenv"])
        run([sys.executable, "-m", "virtualenv", str(venv_dir)])


def venv_python(venv_dir: Path) -> Path:
    return venv_dir / "bin" / "python"


def install_vllm(python_executable: Path) -> None:
    run([str(python_executable), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"])
    run(
        [
            str(python_executable),
            "-m",
            "pip",
            "install",
            *dependency_index_args(),
            *VLLM_INSTALL_REQUIREMENTS,
        ]
    )
    overrides = dependency_override_constraints()
    if overrides:
        run(
            [
                str(python_executable),
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                *overrides,
            ]
        )


def install_document_kv_package(python_executable: Path, install_spec: str) -> None:
    run([str(python_executable), "-m", "pip", "install", "--no-deps", install_spec])


def installed_package_version(python_executable: Path, package_name: str) -> str:
    completed = subprocess.run(
        [str(python_executable), "-m", "pip", "show", package_name],
        check=True,
        capture_output=True,
        text=True,
    )
    for line in completed.stdout.splitlines():
        if line.startswith("Version:"):
            return line.split(":", 1)[1].strip()
    return "unknown"


def probe_vllm_import(
    python_executable: Path,
    output_path: Path,
    *,
    timeout_seconds: float,
    env: dict[str, str] | None = None,
) -> None:
    code = """
import importlib.metadata as md
import json
import torch
import vllm
import vllm.entrypoints.openai.api_server
import document_kv_cache
import vllm_kv_injection.vllm_dynamic_connector as document_kv_vllm_connector
from document_kv_cache.vllm_smoke import build_vllm_native_provider_probe_record
from vllm_kv_injection.vllm_transfer_config import document_kv_transfer_config

transfer_config = document_kv_transfer_config()
payload = {
    "ok": True,
    "torch_version": torch.__version__,
    "cuda_available": torch.cuda.is_available(),
    "cuda_device_count": torch.cuda.device_count(),
    "vllm_version": md.version("vllm"),
    "document_kv_cache_version": md.version("cachet-kv"),
    "document_kv_cache_module": document_kv_cache.__name__,
    "document_kv_connector_module": document_kv_vllm_connector.__name__,
    "document_kv_connector": transfer_config["kv_connector"],
}
payload.update(build_vllm_native_provider_probe_record(transfer_config))
if torch.cuda.is_available():
    payload["cuda_device_name"] = torch.cuda.get_device_name(0)
print(json.dumps(payload, sort_keys=True), flush=True)
"""
    argv = [str(python_executable), "-c", code]
    print("+", " ".join([argv[0], "-c", "<vllm import probe>"]), flush=True)
    try:
        completed = subprocess.run(
            argv,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env=env or serving_process_env(),
        )
    except subprocess.TimeoutExpired as exc:
        record = {
            "ok": False,
            "error_type": "TimeoutExpired",
            "error": f"vLLM import probe timed out after {timeout_seconds:.1f}s",
            "stdout_tail": tail_text(exc.stdout),
            "stderr_tail": tail_text(exc.stderr),
        }
        write_json(output_path, record)
        raise RuntimeError(record["error"]) from exc

    record = {
        "ok": completed.returncode == 0,
        "returncode": completed.returncode,
        "stdout_tail": tail_text(completed.stdout),
        "stderr_tail": tail_text(completed.stderr),
    }
    if completed.returncode == 0:
        record.update(last_json_object(completed.stdout))
    write_json(output_path, record)
    if completed.returncode != 0:
        raise RuntimeError(f"vLLM import probe failed with return code {completed.returncode}")


def last_json_object(text: str) -> dict[str, object]:
    for line in reversed(text.splitlines()):
        try:
            parsed = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed
    return {}


def write_smoke_datasets(local_dir: Path) -> dict[str, Path]:
    paths = {}
    for dataset, record in smoke_dataset_records().items():
        path = local_dir / f"{dataset}.jsonl"
        path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
        paths[dataset] = path
    return paths


def benchmark_dataset_paths(config: VLLMSmokeBenchmarkConfig) -> dict[str, Path]:
    if config.dataset_specs:
        return parse_dataset_specs(config.dataset_specs)
    return write_smoke_datasets(config.local_dir)


def _is_sha256_hex(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789abcdef" for character in value)


def parse_dataset_specs(
    dataset_specs: tuple[str, ...],
    *,
    require_all_datasets: bool = True,
) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for spec in dataset_specs:
        dataset, separator, raw_path = spec.partition("=")
        if not separator or not dataset or not raw_path:
            raise ValueError("dataset specs must use DATASET=JSONL_PATH syntax")
        if dataset not in SMOKE_DATASETS:
            raise ValueError(f"Unsupported V1 smoke dataset {dataset!r}")
        if dataset in paths:
            raise ValueError(f"duplicate dataset spec for {dataset!r}")
        paths[dataset] = Path(_cluster_file_path(raw_path))
    missing = set(SMOKE_DATASETS).difference(paths)
    if missing and require_all_datasets:
        raise ValueError(f"dataset specs missing required V1 datasets: {sorted(missing)}")
    if not paths:
        raise ValueError("dataset specs must name at least one V1 dataset")
    return {dataset: paths[dataset] for dataset in SMOKE_DATASETS if dataset in paths}


def smoke_dataset_records() -> dict[str, dict[str, object]]:
    return {
        "biography": {
            "example_id": "biography-smoke-1",
            "dataset": "biography",
            "query": "Which person is described in the biography?",
            "expected_answer": "Katherine Johnson",
            "documents": [
                {
                    "document_id": "katherine-johnson",
                    "title": "Katherine Johnson",
                    "text": (
                        "Katherine Johnson was a NASA mathematician whose orbital mechanics calculations "
                        "supported early crewed spaceflight missions."
                    ),
                }
            ],
        },
        "hotpotqa": {
            "example_id": "hotpotqa-smoke-1",
            "dataset": "hotpotqa",
            "query": "The landmark discussed in the first document is located in which city?",
            "expected_answer": "Paris",
            "documents": [
                {
                    "document_id": "eiffel-tower",
                    "title": "Eiffel Tower",
                    "text": "The Eiffel Tower is a wrought-iron landmark on the Champ de Mars.",
                },
                {
                    "document_id": "paris",
                    "title": "Paris",
                    "text": "The Champ de Mars is a large public greenspace in Paris, France.",
                },
            ],
        },
        "musique": {
            "example_id": "musique-smoke-1",
            "dataset": "musique",
            "query": "Who is the mathematician connected to the engine described by Charles Babbage?",
            "expected_answer": "Ada Lovelace",
            "documents": [
                {
                    "document_id": "analytical-engine",
                    "title": "Analytical Engine",
                    "text": "Charles Babbage designed the Analytical Engine as a proposed mechanical computer.",
                },
                {
                    "document_id": "ada-lovelace",
                    "title": "Ada Lovelace",
                    "text": "Ada Lovelace wrote notes about the Analytical Engine and is known for early computing work.",
                },
            ],
        },
        "niah": {
            "example_id": "niah-smoke-1",
            "dataset": "niah",
            "query": "What is the hidden target phrase?",
            "expected_answer": "cerulean lantern",
            "documents": [
                {
                    "document_id": "haystack",
                    "title": "Needle Haystack",
                    "text": (
                        "Most of this context is filler for the retrieval smoke test. "
                        "The hidden target phrase is cerulean lantern. "
                        "Only the exact hidden phrase should be returned."
                    ),
                }
            ],
        },
    }


def dataset_args(dataset_paths: dict[str, Path]) -> list[str]:
    args: list[str] = []
    for dataset in SMOKE_DATASETS:
        args.extend(["--dataset", f"{dataset}={dataset_paths[dataset]}"])
    return args


def build_vllm_server_args(
    config: VLLMSmokeBenchmarkConfig,
    python_executable: Path,
    *,
    telemetry_jsonl: Path | None = None,
    served_checkpoint: str | None = None,
) -> list[str]:
    """vLLM server command; ``served_checkpoint`` serves a local merged checkpoint instead of the hub model."""

    args = [
        str(python_executable),
        "-u",
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        HF_MODEL_ID if served_checkpoint is None else served_checkpoint,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        config.server_host,
        "--port",
        str(config.server_port),
        "--dtype",
        "bfloat16",
        "--max-model-len",
        str(config.max_model_len),
        "--max-num-seqs",
        str(config.max_num_seqs),
        "--gpu-memory-utilization",
        str(config.gpu_memory_utilization),
        "--kv-transfer-config",
        document_kv_transfer_config_json(
            payload_cache_max_bytes=config.payload_cache_max_bytes or None,
            telemetry_jsonl=None if telemetry_jsonl is None else str(telemetry_jsonl),
        ),
        "--trust-remote-code",
        "--no-enable-log-requests",
    ]
    if config.release_benchmark is not None:
        layout = layout_for_model(SERVED_MODEL_NAME, dtype=RELEASE_HANDOFF_DTYPE)
        if served_checkpoint is None:
            args.extend(
                [
                    "--revision",
                    config.release_benchmark.model_revision,
                    "--tokenizer-revision",
                    config.release_benchmark.model_revision,
                ]
            )
        args.extend(["--block-size", str(layout.block_size)])
    elif served_checkpoint is not None:
        raise ValueError("only release benchmarks serve a merged checkpoint")
    return args


def start_vllm_server(
    config: VLLMSmokeBenchmarkConfig,
    python_executable: Path,
    log_path: Path,
    *,
    telemetry_jsonl: Path | None = None,
    served_checkpoint: str | None = None,
) -> subprocess.Popen[str]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    argv = build_vllm_server_args(
        config,
        python_executable,
        telemetry_jsonl=telemetry_jsonl,
        served_checkpoint=served_checkpoint,
    )
    env = server_env(config)
    if config.release_benchmark is not None:
        env.update(release_server_env(config.release_benchmark))
    print("+", " ".join(argv), flush=True)
    with log_path.open("w", encoding="utf-8") as log_handle:
        return subprocess.Popen(
            argv,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
            start_new_session=True,
        )


def wait_for_port_release(config: VLLMSmokeBenchmarkConfig, *, timeout_seconds: float = 120.0) -> None:
    """Fail rather than let a lingering server answer the next server's readiness check."""

    deadline = time.monotonic() + timeout_seconds
    while True:
        try:
            with socket.create_connection((config.client_host, config.server_port), timeout=1):
                pass
        except OSError:
            return
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"port {config.server_port} on {config.client_host} is still accepting connections "
                f"{timeout_seconds:g}s after the previous server was stopped"
            )
        time.sleep(1)


def wait_for_server(
    server: subprocess.Popen[str],
    log_path: Path,
    config: VLLMSmokeBenchmarkConfig,
    *,
    timeout_seconds: float = 900.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    health_url = f"{config.server_base_url}/health"
    models_url = f"{config.server_base_url}/v1/models"
    last_model_error = ""
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"vLLM server exited with {server.returncode}; log tail:\n{tail(log_path)}")
        try:
            with urllib.request.urlopen(health_url, timeout=5) as response:
                if 200 <= response.status < 300:
                    model_ids = fetch_served_model_ids(models_url)
                    if SERVED_MODEL_NAME in model_ids:
                        return
                    last_model_error = f"health OK but served models were {sorted(model_ids)!r}"
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, KeyError, TypeError) as exc:
            last_model_error = str(exc)
            pass
        time.sleep(5)
    raise TimeoutError(
        f"Timed out waiting for vLLM model {SERVED_MODEL_NAME!r} at {config.server_base_url}; "
        f"last readiness error: {last_model_error}; log tail:\n{tail(log_path)}"
    )


def fetch_served_model_ids(models_url: str) -> set[str]:
    with urllib.request.urlopen(models_url, timeout=5) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return {
        item["id"]
        for item in payload["data"]
        if isinstance(item, dict) and isinstance(item.get("id"), str)
    }


def build_benchmark_runner_args(
    config: VLLMSmokeBenchmarkConfig,
    dataset_paths: dict[str, Path],
    *,
    cache_arm: BenchmarkArm | None = None,
) -> list[str]:
    args = [
        sys.executable,
        "-m",
        "document_kv_cache.benchmark_runner",
        "--suite-id",
        config.benchmark_id,
        "--base-url",
        config.server_base_url,
        "--model-id",
        SERVED_MODEL_NAME,
        "--hardware-target",
        config.hardware_target,
        "--max-tokens",
        str(config.max_tokens),
        "--timeout-seconds",
        str(config.timeout_seconds),
        "--repeats",
        str(config.benchmark_repeats),
        "--server-usage",
        "--output-json",
        str(config.benchmark_output_path),
    ]
    if config.uses_prepared_datasets:
        args.extend(
            [
                "--cache-base-url",
                config.server_base_url,
                "--baseline-extra-body-json",
                json.dumps({"cache_salt": BASELINE_PREFIX_CACHE_SALT}, sort_keys=True),
                "--cache-extra-body-json",
                json.dumps({"cache_salt": CACHE_PREFIX_CACHE_SALT}, sort_keys=True),
                "--prefix-cache-salt-mode",
                PREPARED_PREFIX_CACHE_SALT_MODE,
            ]
        )
    if cache_arm is not None:
        for arm in (baseline_prefill_arm(), cache_arm):
            args.extend(["--arm-spec-json", json.dumps(benchmark_arm_spec(arm), sort_keys=True)])
    args.extend(dataset_args(dataset_paths))
    return args


def terminate_process(process: subprocess.Popen[str]) -> None:
    """Stop a server started by ``start_vllm_server`` and every worker in its session."""

    if process.poll() is None:
        _signal_process_group(process, signal.SIGTERM)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            _signal_process_group(process, signal.SIGKILL)
            process.wait(timeout=30)
    _signal_process_group(process, signal.SIGKILL)


def _signal_process_group(process: subprocess.Popen[str], sig: signal.Signals) -> None:
    try:
        os.killpg(process.pid, sig)
    except (ProcessLookupError, PermissionError):
        if process.poll() is None:
            process.send_signal(sig)


def write_json(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def copy_file_if_exists(source_path: Path, target_path: Path) -> None:
    if source_path.exists():
        target_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_path, target_path)


def server_env(config: VLLMSmokeBenchmarkConfig) -> dict[str, str]:
    env = serving_process_env()
    env.update(vllm_server_env_overrides())
    env["HF_HOME"] = str(config.hf_cache_dir)
    paths = cuda_wheel_env_paths(config)
    _prepend_env_paths(env, "CPATH", paths["include"])
    _prepend_env_paths(env, "LIBRARY_PATH", paths["library"])
    _prepend_env_paths(env, "LD_LIBRARY_PATH", paths["library"])
    return env


def release_server_env(release: VLLMReleaseBenchmarkConfig) -> dict[str, str]:
    """Pin the provider settings a release server loads with, over the job's environment.

    The release runner evicts each cache request's payload before sending it, so
    the provider only checks that each read starts with no resident pages. Every
    load is a full load with the declared cold-load strategy.
    """

    env = {
        DOCUMENT_KV_EVICT_PAGE_CACHE_ENV: RELEASE_PAGE_CACHE_EVICTION,
        COLD_LOAD_STRATEGY_ENV: release.cold_load_strategy,
        PARTIAL_LOAD_FRACTION_ENV: "1",
        **release.scale_table_env,
    }
    readers = release.effective_cold_load_readers
    if readers is not None:
        env[COLD_LOAD_READERS_ENV] = str(readers)
    return env


def release_cold_load_strategy_issues(
    release: VLLMReleaseBenchmarkConfig,
    telemetry_jsonl: Path,
) -> list[str]:
    """Name the successful cache loads that did not use the declared strategy.

    The provider falls back to ``serial`` for a load the strategy cannot serve
    and records the strategy it used in the load record's ``cold_load`` block,
    which it omits for ``serial`` full loads.
    """

    readers = release.effective_cold_load_readers
    issues = []
    for line in telemetry_jsonl.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        if record.get("record_type") != VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE or record.get("success") is not True:
            continue
        cold_load = record.get("cold_load") or {}
        strategy = cold_load.get("strategy", "serial")
        if strategy != release.cold_load_strategy:
            issues.append(f"{record.get('request_id')} loaded with {strategy}")
        elif readers is not None and cold_load.get("readers") != readers:
            issues.append(f"{record.get('request_id')} loaded with {cold_load.get('readers')} readers")
        elif release.cold_load_sidecars is not None and cold_load.get("chunk_digest", "sha256") != release.chunk_digest:
            issues.append(f"{record.get('request_id')} verified {cold_load.get('chunk_digest', 'sha256')} chunk digests")
    return issues


def release_recompute_issues(release: VLLMReleaseBenchmarkConfig, telemetry_jsonl: Path) -> list[str]:
    """Name the cache requests whose tokens were not recomputed once for each load, as their method defines.

    A preempted request loads and recomputes again, so its records come in pairs.
    """

    if not release.recomputes_selectively:
        return []
    ratio = selective_recompute_method_config(release.cache_method)["selection"]["ratio"]
    plan = method_spec(release.cache_method).reuse_plan()
    assert plan.token_selector is not None and plan.token_recomputer is not None
    expected = {
        "cache_method": release.cache_method,
        "token_selector": plan.token_selector.to_record(),
        "token_recomputer": plan.token_recomputer.to_record(),
    }
    loads: Counter[str] = Counter()
    recomputes: Counter[str] = Counter()
    issues = []
    for line in telemetry_jsonl.read_text(encoding="utf-8").splitlines():
        record = json.loads(line)
        request_id = str(record.get("request_id"))
        if record.get("success") is not True:
            continue
        if record.get("record_type") == VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE:
            loads[request_id] += 1
        elif record.get("record_type") == DOCUMENT_KV_RECOMPUTE_RECORD_TYPE:
            recomputes[request_id] += 1
            count = selection_count(record["context_tokens"], ratio, eligible_tokens=record["eligible_tokens"])
            if record["recomputed_tokens"] != count:
                issues.append(f"{request_id} recomputed {record['recomputed_tokens']} tokens, not {count}")
            if any(record.get(field) != value for field, value in expected.items()):
                issues.append(f"{request_id} recomputed with another method's selection")
    if not loads:
        issues.append("no cache request was loaded")
    issues.extend(
        f"{request_id} loaded {loads[request_id]} time(s) but recomputed {recomputes[request_id]}"
        for request_id in sorted(loads | recomputes)
        if loads[request_id] != recomputes[request_id]
    )
    return issues


def vllm_server_env_overrides() -> dict[str, str]:
    return {
        "PYTHONUNBUFFERED": "1",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
        # Databricks' system nvcc can be older than the CUDA 13 headers in the
        # vLLM wheel stack. The native sampler still exercises Cachet KV import
        # while avoiding FlashInfer sampler JIT during the smoke.
        VLLM_USE_FLASHINFER_SAMPLER_ENV: "0",
    }


def cuda_wheel_env_paths(config: VLLMSmokeBenchmarkConfig) -> dict[str, list[str]]:
    site_packages = site_packages_dirs(config)
    include_paths = _existing_paths(
        include_dir
        for site_package_dir in site_packages
        for include_dir in sorted((site_package_dir / "nvidia").glob("*/include"))
    )
    library_paths = _existing_paths(
        library_dir
        for site_package_dir in site_packages
        for library_dir in sorted((site_package_dir / "nvidia").glob("*/lib"))
    )
    return {"include": include_paths, "library": library_paths}


def site_packages_dirs(config: VLLMSmokeBenchmarkConfig) -> list[Path]:
    lib_dir = config.venv_dir / "lib"
    if not lib_dir.exists():
        return []
    return sorted(
        site_packages
        for python_dir in lib_dir.glob("python*")
        for site_packages in (python_dir / "site-packages",)
        if site_packages.is_dir()
    )


def _existing_paths(paths: Iterable[Path]) -> list[str]:
    existing = []
    seen = set()
    for path in paths:
        path = Path(path)
        if not path.is_dir():
            continue
        text = str(path)
        if text in seen:
            continue
        seen.add(text)
        existing.append(text)
    return existing


def _prepend_env_paths(env: dict[str, str], name: str, paths: list[str]) -> None:
    if not paths:
        return
    current = env.get(name)
    env[name] = os.pathsep.join([*paths, current] if current else paths)


def tail_text(text: str | bytes | None, *, max_chars: int = 12000) -> str:
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    return text[-max_chars:]


def tail(path: Path, *, lines: int = 120) -> str:
    if not path.exists():
        return "<missing log>"
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def parse_args(argv: list[str] | None = None) -> VLLMSmokeBenchmarkConfig:
    parser = argparse.ArgumentParser(description="Run a Qwen3/vLLM V1 benchmark smoke on Databricks g5/g6.")
    parser.add_argument("--benchmark-id", required=True)
    parser.add_argument("--output-dir", required=True)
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
        help=(
            f"vLLM context length. Defaults to {DEFAULT_MAX_MODEL_LEN}, or "
            f"{RELEASE_MAX_MODEL_LEN} for release benchmarks."
        ),
    )
    parser.add_argument("--max-num-seqs", type=int, default=2)
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        help=(
            f"Defaults to {DEFAULT_GPU_MEMORY_UTILIZATION}, or {RELEASE_GPU_MEMORY_UTILIZATION} for release "
            "benchmarks, which stage long cache payloads on the GPU outside vLLM's budget."
        ),
    )
    parser.add_argument(
        "--hardware-target",
        choices=SUPPORTED_V1_HARDWARE_TARGETS,
        default=DEFAULT_HARDWARE_TARGET,
        help="V1 hardware target recorded in benchmark metadata.",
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
        "--package-install-spec",
        help=(
            "Cachet wheel path or source checkout to install into the isolated vLLM environment. "
            f"Defaults to ${DOCUMENT_KV_PACKAGE_INSTALL_SPEC_ENV} or the local source checkout."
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
            "Generate Cachet handoff bundles for the prepared datasets before starting vLLM. "
            "Value must be a module:callable returning a KVChunkGenerator."
        ),
    )
    parser.add_argument(
        "--benchmark-handoff-output-dir",
        help="Output directory for generated handoff bundles and enriched JSONL. Defaults under --output-dir.",
    )
    parser.add_argument("--benchmark-handoff-dtype", default="bfloat16")
    parser.add_argument("--benchmark-handoff-align-bytes", type=int, default=4096)
    parser.add_argument(
        "--benchmark-handoff-allow-uncontracted-artifact",
        action="store_true",
        help=(
            "Debug-only opt-out: allow handoff generation without the registered "
            "method's complete artifact contract."
        ),
    )
    _add_release_benchmark_arguments(
        parser,
        raw_dataset_help=(
            "Run the publication release benchmark from this raw V1 dataset. Repeat for all four "
            "V1 datasets. The plan prepares rows, generates Vanilla handoffs on local disk, runs "
            "each arm against its own vLLM server with cold payload reads, then merges and gates "
            "the comparison on latency."
        ),
    )
    args = parser.parse_args(argv)
    output_dir = Path(_cluster_file_path(args.output_dir))
    handoff_generation = _handoff_generation_config_from_args(args, output_dir=output_dir)
    release_benchmark = _release_benchmark_config_from_args(args)
    return VLLMSmokeBenchmarkConfig(
        benchmark_id=args.benchmark_id,
        output_dir=output_dir,
        max_tokens=args.max_tokens,
        timeout_seconds=args.timeout_seconds,
        import_probe_timeout_seconds=args.import_probe_timeout_seconds,
        server_start_timeout_seconds=args.server_start_timeout_seconds,
        local_root=Path(args.local_root),
        server_host=args.server_host,
        server_port=args.server_port,
        client_host=args.client_host,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        benchmark_repeats=args.benchmark_repeats,
        hardware_target=args.hardware_target,
        payload_cache_max_bytes=args.payload_cache_max_bytes,
        dataset_specs=tuple(args.dataset or ()),
        package_install_spec=args.package_install_spec,
        handoff_generation=handoff_generation,
        release_benchmark=release_benchmark,
        further_releases=_further_releases_from_args(args, release_benchmark),
    )


def _add_release_benchmark_arguments(parser: argparse.ArgumentParser, *, raw_dataset_help: str) -> None:
    parser.add_argument(
        "--release-raw-dataset",
        action="append",
        default=None,
        metavar="DATASET=JSONL_PATH",
        help=raw_dataset_help,
    )
    parser.add_argument(
        "--release-limit-per-dataset",
        type=int,
        default=RELEASE_LIMIT_PER_DATASET,
        help=f"Rows prepared per raw dataset (default {RELEASE_LIMIT_PER_DATASET}).",
    )
    parser.add_argument("--release-warmups", type=int, default=1)
    parser.add_argument("--release-model-revision", default=QWEN3_4B_INSTRUCT_HF_REVISION)
    parser.add_argument(
        "--release-cache-method",
        choices=tuple(RELEASE_GENERATOR_FACTORIES),
        default=RELEASE_CACHE_METHOD,
        help=(
            f"Cache arm method (default {RELEASE_CACHE_METHOD}). kv_packet also needs "
            "--release-method-config-digest and the --release-kv-packet-adapter-* options; "
            "attuner needs --release-method-config-digest and the --release-attuner-checkpoint* options; "
            "infoflow_kv and cacheblend need nothing more."
        ),
    )
    parser.add_argument(
        "--release-further-arm-json",
        action="append",
        default=[],
        metavar="JSON",
        help=(
            "Serve another cache method in the same job, after the first: a JSON object with cache_method and "
            f"that method's own fields ({', '.join(RELEASE_ARM_FIELDS[1:])}). Repeat for each. "
            "Every method is gated on its own and shares one full-prefill arm."
        ),
    )
    parser.add_argument(
        "--release-generator-factory",
        help="Handoff generator factory (default: the cache method's own generator).",
    )
    parser.add_argument(
        "--release-method-config-digest",
        default="",
        help="Method config digest the cache arm declares and its artifacts must carry.",
    )
    parser.add_argument("--release-kv-packet-adapter-path", default="", help="KV Packet adapter file.")
    parser.add_argument(
        "--release-kv-packet-adapter-sha256",
        default="",
        help="Expected kv_packet_adapter_digest of the adapter's vectors.",
    )
    parser.add_argument(
        "--release-kv-packet-adapter-source",
        default="",
        help="Adapter provenance for its identity record, such as repository@commit:path.",
    )
    parser.add_argument(
        "--release-attuner-checkpoint",
        default="",
        help="Merged Attuner checkpoint directory the cache arm's vLLM server loads.",
    )
    parser.add_argument(
        "--release-attuner-checkpoint-sha256",
        default="",
        help="Expected merged_checkpoint_sha256 of that checkpoint, from its sidecar.",
    )
    parser.add_argument(
        "--release-cold-load-strategy",
        choices=COLD_LOAD_STRATEGIES,
        default=RELEASE_COLD_LOAD_STRATEGY,
        help=(
            f"vLLM provider cold-load strategy for every cache load (default {RELEASE_COLD_LOAD_STRATEGY}). "
            "The plan builds the sidecars parallel and layerwise need, and the run fails if any "
            "cache load falls back to another strategy."
        ),
    )
    parser.add_argument(
        "--release-cold-load-readers",
        type=int,
        help=(
            "Cold-load readers for pipelined, parallel or layerwise "
            f"(default {RELEASE_COLD_LOAD_READERS}); pipelined reads on one thread "
            "and sizes its read-ahead from this."
        ),
    )
    parser.add_argument(
        "--release-chunk-digest",
        choices=PAYLOAD_CHUNK_DIGESTS,
        default=DEFAULT_PAYLOAD_CHUNK_DIGEST,
        help="Hash that parallel and layerwise loads verify each payload chunk with (default %(default)s).",
    )
    parser.add_argument(
        "--release-kv-scale-table",
        default="",
        help="Store and load one-byte KV with this scale table instead of bf16 (see document_kv_cache.kv_scale_table).",
    )
    parser.add_argument("--release-kv-scale-table-sha256", default="", help="Expected SHA-256 of that table.")
    parser.add_argument(
        "--release-request-parallelism",
        type=_parse_request_parallelism,
        default=(1,),
        metavar="LEVELS",
        help=(
            "Comma-separated closed-loop concurrency levels, such as 1,2,4 (default 1). "
            "Each arm runs once per level on a fresh vLLM server after one handoff generation."
        ),
    )
    parser.add_argument(
        "--release-force-output-length",
        action="store_true",
        help="Send ignore_eos so every response emits exactly --max-tokens tokens.",
    )
    parser.add_argument(
        "--release-input-tokens-target",
        type=int,
        help="Logical prompt tokens the gate requires of every request.",
    )
    parser.add_argument(
        "--release-payload-residency",
        choices=RELEASE_PAYLOAD_RESIDENCIES,
        default="cold",
        help=(
            "cold (default) evicts each cache request's payload from the page cache before "
            "it is sent; resident keeps the file each load reads in host RAM and requires "
            "every load to find all of its pages resident. Resident runs are not cold "
            "release evidence."
        ),
    )


def _parse_request_parallelism(value: str) -> tuple[int, ...]:
    try:
        return tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("request parallelism levels must be comma-separated integers") from exc


def _further_releases_from_args(
    args: argparse.Namespace,
    first: VLLMReleaseBenchmarkConfig | None,
) -> tuple[VLLMReleaseBenchmarkConfig, ...]:
    arms = [json.loads(raw) for raw in args.release_further_arm_json]
    if arms and first is None:
        raise ValueError("--release-further-arm-json needs --release-raw-dataset")
    if not all(isinstance(arm, Mapping) for arm in arms):
        raise ValueError("--release-further-arm-json must be a JSON object")
    return tuple(VLLMReleaseBenchmarkConfig.further_arm(first, arm) for arm in arms if first is not None)


def _release_benchmark_config_from_args(args: argparse.Namespace) -> VLLMReleaseBenchmarkConfig | None:
    if args.release_raw_dataset is None:
        return None
    return VLLMReleaseBenchmarkConfig(
        raw_dataset_specs=tuple(args.release_raw_dataset),
        generator_factory=args.release_generator_factory or RELEASE_GENERATOR_FACTORIES[args.release_cache_method],
        cache_method=args.release_cache_method,
        model_revision=args.release_model_revision,
        limit_per_dataset=args.release_limit_per_dataset,
        warmups=args.release_warmups,
        cold_load_strategy=args.release_cold_load_strategy,
        cold_load_readers=args.release_cold_load_readers,
        chunk_digest=args.release_chunk_digest,
        kv_scale_table=args.release_kv_scale_table,
        kv_scale_table_sha256=args.release_kv_scale_table_sha256,
        method_config_digest=args.release_method_config_digest,
        kv_packet_adapter_path=args.release_kv_packet_adapter_path,
        kv_packet_adapter_sha256=args.release_kv_packet_adapter_sha256,
        kv_packet_adapter_source=args.release_kv_packet_adapter_source,
        attuner_checkpoint=args.release_attuner_checkpoint,
        attuner_checkpoint_sha256=args.release_attuner_checkpoint_sha256,
        request_parallelism=args.release_request_parallelism,
        force_output_length=args.release_force_output_length,
        input_tokens_target=args.release_input_tokens_target,
        payload_residency=args.release_payload_residency,
    )


def _handoff_generation_config_from_args(
    args: argparse.Namespace,
    *,
    output_dir: Path,
) -> VLLMPreparedHandoffGenerationConfig | None:
    if args.benchmark_handoff_generator_factory is None:
        if args.benchmark_handoff_output_dir is not None:
            raise ValueError(
                "--benchmark-handoff-output-dir requires --benchmark-handoff-generator-factory"
            )
        return None
    output = args.benchmark_handoff_output_dir or str(output_dir / "generated-handoffs")
    return VLLMPreparedHandoffGenerationConfig(
        generator_factory=args.benchmark_handoff_generator_factory,
        output_dir=Path(_cluster_file_path(output)),
        dtype=args.benchmark_handoff_dtype,
        align_bytes=args.benchmark_handoff_align_bytes,
        require_artifact_contract=not args.benchmark_handoff_allow_uncontracted_artifact,
    )


def main(argv: list[str] | None = None) -> int:
    run_vllm_smoke_benchmark(parse_args(argv))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
