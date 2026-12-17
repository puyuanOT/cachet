from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest
from hashlib import sha256
import ctypes
import functools
import json
import math
import mmap
import os
import random
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Callable, Literal, Protocol

if TYPE_CHECKING:
    from document_kv_cache.methods import MethodRegistry

from document_kv_cache._benchmark_datasets import (
    _validate_benchmark_jsonl_record as _validate_benchmark_jsonl_record,
    load_benchmark_jsonl,
    load_jsonl_suite,
    load_v1_jsonl_suite,
)
from document_kv_cache._benchmark_manifest import (
    BENCHMARK_EXPERIMENT_MANIFEST_RECORD_TYPE,
    _build_experiment_manifest,
    _kv_transfer_params_for_arm,
    _resolve_reference_arm_id,
    _sha256_json,
    _validate_comparison_design,
    benchmark_experiment_manifest_to_record,
)
from document_kv_cache._benchmark_records import (
    BENCHMARK_RUN_RECORD_TYPE,
    benchmark_experiment_manifest_from_record,
    benchmark_record_aggregate_issues,
    benchmark_record_payload_digest,
    benchmark_run_result_from_record,
    benchmark_run_result_payload_to_record,
    benchmark_run_result_to_evidence_record,
    benchmark_run_result_to_record,
    merge_isolated_benchmark_run_records,
    write_benchmark_run_result_json,
)
from document_kv_cache.benchmarks import (
    CACHE_REUSE_ARM,
    DEFAULT_HARDWARE_TARGET,
    DEFAULT_V1_MODEL_ID,
    DOCUMENT_KV_ARTIFACT_ID_PARAM,
    DOCUMENT_KV_CACHE_METHOD_PARAM,
    DOCUMENT_KV_DOCUMENT_WRAP_PARAM,
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DOCUMENT_KV_HANDOFF_RECORD_PARAM,
    DOCUMENT_KV_PAYLOAD_URI_PARAM,
    DOCUMENT_KV_REQUEST_ID_PARAM,
    DOCUMENT_KV_RUNTIME_PREFIX_TEXT_PARAM,
    BenchmarkArm,
    BenchmarkDocumentWrap,
    BenchmarkExample,
    BenchmarkPromptParts,
    BenchmarkSuite,
    DatasetScoreContext,
    DatasetScorer,
    InferenceMeasurement,
    DatasetScorerRegistry,
    baseline_prefill_arm,
    benchmark_served_prompt,
    build_prompt_parts,
    compare_to_baseline,
    document_kv_cache_arm,
    final_answer_measurement_metadata,
    require_runnable_cachet_benchmark_arm,
    summarize_measurements,
    validate_v1_dataset,
    validate_v1_hardware_target,
)
from document_kv_cache._benchmark_models import (
    BENCHMARK_DECODE_SETTING_KEYS,
    EMPTY_REQUEST_CUSTOMIZATION_DIGEST,
    BenchmarkArmEnvironment,
    BenchmarkArmManifest,
    BenchmarkExecutionWindow,
    BenchmarkExperimentManifest,
    BenchmarkManifestContext,
    BenchmarkRunResult,
    BenchmarkScorerManifest,
    _deep_freeze_json_mapping,
    _json_object_mapping,
    _validate_non_empty_string,
    _validate_non_negative_finite_number,
    _validate_positive_finite_number,
    _validate_positive_int,
    _validated_decode_settings,
)
from document_kv_cache.quality_v2 import (
    QUALITY_V2_MAX_TOKENS,
    QUALITY_V2_PROMPT_TEMPLATE_VERSION,
    quality_v2_scorer_registry,
)
from document_kv_cache.storage import local_path
from vllm_kv_injection.cold_load import COLD_LOAD_SIDECAR_SUFFIX, LAYER_MAJOR_SUFFIX


DEFAULT_OPENAI_COMPLETIONS_ENDPOINT = "/v1/completions"
PREFIX_CACHE_SALT_MODES = ("static", "per_request")



__all__ = [
    "BENCHMARK_RUN_RECORD_TYPE",
    "BENCHMARK_EXPERIMENT_MANIFEST_RECORD_TYPE",
    "DEFAULT_OPENAI_COMPLETIONS_ENDPOINT",
    "BenchmarkGeneration",
    "BenchmarkEngineRequest",
    "BenchmarkEngine",
    "BenchmarkRunResult",
    "BenchmarkExecutionWindow",
    "BenchmarkArmManifest",
    "BenchmarkArmEnvironment",
    "BenchmarkScorerManifest",
    "BenchmarkExperimentManifest",
    "BenchmarkManifestContext",
    "OpenAICompatibleBenchmarkConfig",
    "OpenAICompatibleEngineFactory",
    "default_benchmark_arms",
    "run_benchmark_suite",
    "load_jsonl_suite",
    "load_v1_jsonl_suite",
    "load_benchmark_jsonl",
    "benchmark_run_result_payload_to_record",
    "benchmark_run_result_to_record",
    "benchmark_run_result_to_evidence_record",
    "benchmark_record_payload_digest",
    "benchmark_experiment_manifest_to_record",
    "benchmark_experiment_manifest_from_record",
    "benchmark_run_result_from_record",
    "merge_isolated_benchmark_run_records",
    "benchmark_record_aggregate_issues",
    "parse_benchmark_arm_specs",
    "validate_arm_extra_body_contract",
    "write_benchmark_run_result_json",
    "run_openai_compatible_benchmark",
    "run_openai_compatible_v1_benchmark",
    "main",
]


@dataclass(frozen=True, slots=True)
class BenchmarkGeneration:
    output_text: str
    prompt_tokens: int
    completion_tokens: int
    ttft_seconds: float
    time_to_completion_seconds: float
    metadata: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_generation_text(self.output_text, "output_text")
        _validate_generation_non_negative_int(self.prompt_tokens, "prompt_tokens")
        _validate_generation_non_negative_int(
            self.completion_tokens, "completion_tokens"
        )
        _validate_generation_non_negative_finite_number(
            self.ttft_seconds, "ttft_seconds"
        )
        _validate_generation_non_negative_finite_number(
            self.time_to_completion_seconds,
            "time_to_completion_seconds",
        )
        if self.time_to_completion_seconds < self.ttft_seconds:
            raise ValueError(
                "time_to_completion_seconds must be greater than or equal to ttft_seconds"
            )
        object.__setattr__(self, "metadata", _generation_metadata(self.metadata))


@dataclass(frozen=True, slots=True)
class BenchmarkEngineRequest:
    suite_id: str
    model_id: str
    hardware_target: str
    example: BenchmarkExample
    arm: BenchmarkArm
    prompt_parts: BenchmarkPromptParts
    request_id: str | None = None
    kv_transfer_params: Mapping[str, Any] = field(default_factory=dict)
    repeat_index: int = 1
    physical_prompt_text: str | None = None
    physical_prompt_added_tokens: int = 0

    def __post_init__(self) -> None:
        if self.request_id is not None:
            _validate_non_empty_string(self.request_id, "request_id")
        _validate_positive_int(self.repeat_index, "repeat_index")
        object.__setattr__(
            self,
            "kv_transfer_params",
            _deep_freeze_json_mapping(
                _json_object_mapping(self.kv_transfer_params, "kv_transfer_params")
            ),
        )
        if type(self.physical_prompt_added_tokens) is not int or self.physical_prompt_added_tokens < 0:
            raise ValueError("physical_prompt_added_tokens must be a non-negative integer")
        if self.physical_prompt_text is None:
            if self.physical_prompt_added_tokens:
                raise ValueError("physical_prompt_added_tokens requires physical_prompt_text")
        else:
            _validate_non_empty_string(self.physical_prompt_text, "physical_prompt_text")
            if not self.arm.requires_cachet_handoff:
                raise ValueError("physical_prompt_text requires an arm that serves a Cachet handoff")
            if not self.physical_prompt_text.endswith(self.prompt_parts.cache_suffix_text):
                raise ValueError("physical_prompt_text must end with the logical prompt's live suffix")

    @property
    def logical_prompt_text(self) -> str:
        return self.prompt_parts.prefill_prompt

    @property
    def served_prompt_text(self) -> str:
        """The full prompt this arm posts: the logical prompt, or its physical form.

        A method that adds tokens to the served prompt, such as KV Packet's adapter
        placeholders, posts ``physical_prompt_text``; arms stay paired on the
        logical prompt.
        """

        return self.logical_prompt_text if self.physical_prompt_text is None else self.physical_prompt_text

    @property
    def prompt_text(self) -> str:
        return self.runtime_prompt_text

    @property
    def runtime_prompt_text(self) -> str:
        if self.arm.requires_cachet_handoff:
            runtime_prefix_text = self.kv_transfer_params.get(
                DOCUMENT_KV_RUNTIME_PREFIX_TEXT_PARAM
            )
            if isinstance(runtime_prefix_text, str) and runtime_prefix_text:
                return f"{runtime_prefix_text}{self.prompt_parts.cache_suffix_text}"
            return self.prompt_parts.cache_suffix_text
        return self.prompt_parts.prefill_prompt

    @property
    def cache_prefix_text(self) -> str:
        return self.prompt_parts.cache_prefix_text

    @property
    def cache_suffix_text(self) -> str:
        return self.prompt_parts.cache_suffix_text


class BenchmarkEngine(Protocol):
    def generate(self, request: BenchmarkEngineRequest) -> BenchmarkGeneration: ...


@dataclass(frozen=True, slots=True)
class OpenAICompatibleBenchmarkConfig:
    suite_id: str
    dataset_paths: Mapping[str, str | Path]
    base_url: str
    cache_base_url: str | None = None
    endpoint: str = DEFAULT_OPENAI_COMPLETIONS_ENDPOINT
    cache_endpoint: str | None = None
    model_id: str = DEFAULT_V1_MODEL_ID
    hardware_target: str = DEFAULT_HARDWARE_TARGET
    limit_per_dataset: int | None = None
    repeats: int = 1
    request_parallelism: int = 1
    arm_ids: tuple[str, ...] = ()
    arms: tuple[BenchmarkArm, ...] = ()
    arm_base_urls: Mapping[str, str] = field(default_factory=dict)
    arm_endpoints: Mapping[str, str] = field(default_factory=dict)
    arm_extra_bodies: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    shuffle: bool = False
    seed: int | None = None
    isolate_arms: bool = True
    api_key: str | None = None
    max_tokens: int = QUALITY_V2_MAX_TOKENS
    temperature: float = 0.0
    timeout_seconds: float = 120.0
    stream: bool = True
    cache_runtime_prompt: bool = False
    prompt_token_accounting: Literal["logical", "server_usage"] = "logical"
    baseline_extra_body: Mapping[str, Any] = field(default_factory=dict)
    cache_extra_body: Mapping[str, Any] = field(default_factory=dict)
    prefix_cache_salt_mode: Literal["static", "per_request"] = "static"
    interleave_examples: bool = False
    warmups: int = 0
    evict_page_cache_before_requests: bool = False
    warm_page_cache_before_requests: bool = False
    evidence_policy: Literal["smoke", "canary", "publication"] = "smoke"
    model_revision: str = "unresolved"
    canonical_model_id: str = ""
    tokenizer_id: str = "unresolved"
    tokenizer_revision: str = "unresolved"
    lora_id: str = "base"
    engine_id: str = "unresolved"
    engine_version: str = "unresolved"
    serving_platform: str = "unresolved"
    model_dtype: str = "unresolved"
    model_quantization: str = "none"
    runtime_kv_dtype: str = "unresolved"
    layout_version: str = "unresolved"
    payload_axis_order: str = "unresolved"
    block_size: int | None = None
    key_position_encoding: str = "unresolved"
    rope_theta: float | None = None
    rope_rotary_dim: int | None = None
    tensor_parallel_size: int | None = None
    pipeline_parallel_size: int | None = None
    package_revisions: tuple[tuple[str, str], ...] = ()
    prompt_template_version: str = QUALITY_V2_PROMPT_TEMPLATE_VERSION
    input_tokens_target: int | None = None
    generation_seed: int | None = None
    hardware_fingerprint: str = "unresolved"
    runtime_id: str = "unresolved"
    runtime_version: str = "unresolved"
    storage_identity: str = "unresolved"
    cache_state: str = "unresolved"
    complete_dataset_split: bool = False
    measurement_scopes: tuple[str, ...] = ("latency", "quality")
    comparison_mode: Literal[
        "methods_same_setting", "single_method_setting_variation"
    ] = "methods_same_setting"
    varied_setting: str = ""
    reference_arm_id: str = ""
    suite_contract: Literal["v1", "generalized"] = "v1"

    def __post_init__(self) -> None:
        _validate_non_empty_string(self.suite_id, "suite_id")
        dataset_paths = _validated_dataset_paths(self.dataset_paths)
        if not dataset_paths:
            raise ValueError("dataset_paths must be non-empty")
        if self.suite_contract not in {"v1", "generalized"}:
            raise ValueError("suite_contract must be v1 or generalized")
        if self.suite_contract == "v1":
            for dataset in dataset_paths:
                validate_v1_dataset(dataset)
        _validate_non_empty_string(self.base_url, "base_url")
        if self.cache_base_url is not None:
            _validate_non_empty_string(self.cache_base_url, "cache_base_url")
        _validate_non_empty_string(self.endpoint, "endpoint")
        if self.cache_endpoint is not None:
            _validate_non_empty_string(self.cache_endpoint, "cache_endpoint")
        _validate_non_empty_string(self.model_id, "model_id")
        _validate_non_empty_string(self.hardware_target, "hardware_target")
        if self.suite_contract == "v1":
            validate_v1_hardware_target(self.hardware_target)
        if self.limit_per_dataset is not None and (
            type(self.limit_per_dataset) is not int or self.limit_per_dataset <= 0
        ):
            raise ValueError("limit_per_dataset must be positive when provided")
        _validate_positive_int(self.repeats, "repeats")
        _validate_positive_int(self.request_parallelism, "request_parallelism")
        object.__setattr__(self, "arm_ids", _validated_arm_ids(self.arm_ids))
        arms = tuple(self.arms)
        if self.arm_ids and arms:
            raise ValueError("arm_ids and arms are mutually exclusive")
        if any(not isinstance(arm, BenchmarkArm) for arm in arms):
            raise TypeError("arms entries must be BenchmarkArm")
        if len({arm.arm_id for arm in arms}) != len(arms):
            raise ValueError("arms must not contain duplicate arm ids")
        object.__setattr__(self, "arms", arms)
        if self.seed is not None and type(self.seed) is not int:
            raise ValueError("seed must be an integer when provided")
        if type(self.shuffle) is not bool:
            raise ValueError("shuffle must be a boolean")
        if type(self.interleave_examples) is not bool:
            raise ValueError("interleave_examples must be a boolean")
        _validate_positive_int(self.max_tokens, "max_tokens")
        _validate_non_negative_finite_number(self.temperature, "temperature")
        _validate_positive_finite_number(self.timeout_seconds, "timeout_seconds")
        if type(self.stream) is not bool:
            raise ValueError("stream must be a boolean")
        if type(self.cache_runtime_prompt) is not bool:
            raise ValueError("cache_runtime_prompt must be a boolean")
        if self.api_key is not None and not isinstance(self.api_key, str):
            raise ValueError("api_key must be a string when provided")
        if self.prompt_token_accounting not in {"logical", "server_usage"}:
            raise ValueError(
                "prompt_token_accounting must be 'logical' or 'server_usage'"
            )
        if self.prefix_cache_salt_mode not in PREFIX_CACHE_SALT_MODES:
            raise ValueError("prefix_cache_salt_mode must be 'static' or 'per_request'")
        if self.cache_runtime_prompt and self.cache_base_url is None:
            raise ValueError(
                "cache_runtime_prompt requires cache_base_url; pass the cache proxy URL explicitly"
            )
        object.__setattr__(self, "dataset_paths", MappingProxyType(dataset_paths))
        object.__setattr__(
            self,
            "baseline_extra_body",
            _deep_freeze_json_mapping(
                _json_object_mapping(self.baseline_extra_body, "baseline_extra_body")
            ),
        )
        object.__setattr__(
            self,
            "cache_extra_body",
            _deep_freeze_json_mapping(
                _json_object_mapping(self.cache_extra_body, "cache_extra_body")
            ),
        )
        object.__setattr__(
            self,
            "arm_base_urls",
            MappingProxyType(
                _validated_arm_string_mapping(self.arm_base_urls, "arm_base_urls", arms)
            ),
        )
        object.__setattr__(
            self,
            "arm_endpoints",
            MappingProxyType(
                _validated_arm_string_mapping(self.arm_endpoints, "arm_endpoints", arms)
            ),
        )
        object.__setattr__(
            self,
            "arm_extra_bodies",
            MappingProxyType(
                {
                    arm_id: _deep_freeze_json_mapping(body)
                    for arm_id, body in _validated_arm_json_mapping(
                        self.arm_extra_bodies,
                        "arm_extra_bodies",
                        arms,
                    ).items()
                }
            ),
        )
        _validate_comparable_decode_settings(
            self.baseline_extra_body,
            self.cache_extra_body,
            self.arm_extra_bodies,
            self.arms,
        )
        if type(self.warmups) is not int or self.warmups < 0:
            raise ValueError("warmups must be a non-negative integer")
        if type(self.evict_page_cache_before_requests) is not bool:
            raise ValueError("evict_page_cache_before_requests must be a boolean")
        if type(self.warm_page_cache_before_requests) is not bool:
            raise ValueError("warm_page_cache_before_requests must be a boolean")
        if self.evict_page_cache_before_requests and self.warm_page_cache_before_requests:
            raise ValueError("evict_page_cache_before_requests and warm_page_cache_before_requests exclude each other")
        if self.evidence_policy not in {"smoke", "canary", "publication"}:
            raise ValueError("evidence_policy must be smoke, canary, or publication")
        # Validate all manifest metadata and normalize package/decode settings once.
        context = self.manifest_context
        object.__setattr__(self, "package_revisions", context.package_revisions)
        resolved_arms = self.arms or _benchmark_arms_for_ids(self.arm_ids)
        _validate_comparison_design(
            resolved_arms,
            comparison_mode=self.comparison_mode,
            varied_setting=self.varied_setting,
            reference_arm_id=self.reference_arm_id,
        )

    @property
    def manifest_context(self) -> BenchmarkManifestContext:
        decode_settings = _common_decode_settings(
            self.baseline_extra_body,
            self.cache_extra_body,
            self.arm_extra_bodies,
            self.arms,
        )
        return BenchmarkManifestContext(
            model_revision=self.model_revision,
            canonical_model_id=self.canonical_model_id,
            tokenizer_id=self.tokenizer_id,
            tokenizer_revision=self.tokenizer_revision,
            lora_id=self.lora_id,
            engine_id=self.engine_id,
            engine_version=self.engine_version,
            serving_platform=self.serving_platform,
            model_dtype=self.model_dtype,
            model_quantization=self.model_quantization,
            runtime_kv_dtype=self.runtime_kv_dtype,
            layout_version=self.layout_version,
            payload_axis_order=self.payload_axis_order,
            block_size=self.block_size,
            key_position_encoding=self.key_position_encoding,
            rope_theta=self.rope_theta,
            rope_rotary_dim=self.rope_rotary_dim,
            tensor_parallel_size=self.tensor_parallel_size,
            pipeline_parallel_size=self.pipeline_parallel_size,
            package_revisions=self.package_revisions,
            prompt_template_version=self.prompt_template_version,
            input_tokens_target=self.input_tokens_target,
            max_output_tokens=self.max_tokens,
            temperature=self.temperature,
            stream=self.stream,
            generation_seed=self.generation_seed,
            decode_settings=decode_settings,
            hardware_fingerprint=self.hardware_fingerprint,
            runtime_id=self.runtime_id,
            runtime_version=self.runtime_version,
            storage_identity=self.storage_identity,
            cache_state=self.cache_state,
            complete_dataset_split=self.complete_dataset_split,
            measurement_scopes=self.measurement_scopes,
            comparison_mode=self.comparison_mode,
            varied_setting=self.varied_setting,
            reference_arm_id=self.reference_arm_id,
        )


OpenAICompatibleEngineFactory = Callable[
    [BenchmarkArm, OpenAICompatibleBenchmarkConfig], BenchmarkEngine
]


def _validated_dataset_paths(value: Any) -> dict[str, str | Path]:
    if not isinstance(value, Mapping):
        raise ValueError("dataset_paths must be a mapping")
    paths: dict[str, str | Path] = {}
    for dataset, path in value.items():
        if not isinstance(dataset, str) or not dataset:
            raise ValueError("dataset_paths keys must be non-empty strings")
        if not isinstance(path, (str, Path)):
            raise ValueError(f"dataset_paths.{dataset} must be a path string or Path")
        paths[dataset] = path
    return paths


_RESERVED_ARM_EXTRA_BODY_FIELDS = frozenset(
    {
        "model",
        "prompt",
        "messages",
        "max_tokens",
        "max_completion_tokens",
        "temperature",
        "stream",
        "stream_options",
        "request_id",
        "kv_transfer_params",
    }
)


def _validated_arm_string_mapping(
    value: Any,
    field_name: str,
    arms: Sequence[BenchmarkArm],
) -> dict[str, str]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    known = {arm.arm_id for arm in arms} or {
        arm.arm_id for arm in default_benchmark_arms()
    }
    normalized: dict[str, str] = {}
    for arm_id, item in value.items():
        if arm_id not in known:
            raise ValueError(f"{field_name} references unknown arm {arm_id!r}")
        _validate_non_empty_string(item, f"{field_name}.{arm_id}")
        normalized[arm_id] = item
    return normalized


def _validated_arm_json_mapping(
    value: Any,
    field_name: str,
    arms: Sequence[BenchmarkArm],
) -> dict[str, Mapping[str, Any]]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{field_name} must be a mapping")
    known = {arm.arm_id for arm in arms} or {
        arm.arm_id for arm in default_benchmark_arms()
    }
    normalized: dict[str, Mapping[str, Any]] = {}
    for arm_id, item in value.items():
        if arm_id not in known:
            raise ValueError(f"{field_name} references unknown arm {arm_id!r}")
        normalized[arm_id] = _json_object_mapping(item, f"{field_name}.{arm_id}")
    return normalized


def _decode_settings(extra_body: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: extra_body[key]
        for key in sorted(BENCHMARK_DECODE_SETTING_KEYS.intersection(extra_body))
    }


def _request_customization_digest(
    extra_body: Mapping[str, Any],
    *,
    dynamic_cache_salt: bool,
) -> str:
    """Hash static backend request customizations without retaining raw values."""

    has_dynamic_cache_salt = (
        dynamic_cache_salt
        and isinstance(extra_body.get("cache_salt"), str)
        and bool(extra_body["cache_salt"])
    )
    customization = {
        key: value
        for key, value in extra_body.items()
        if key not in BENCHMARK_DECODE_SETTING_KEYS
        and not (has_dynamic_cache_salt and key == "cache_salt")
    }
    return _sha256_json(customization)


def _validated_request_customization_digests(
    arms: Sequence[BenchmarkArm],
    value: Mapping[str, str] | None,
    *,
    comparison_mode: str,
    varied_setting: str,
) -> dict[str, str]:
    arm_ids = {arm.arm_id for arm in arms}
    if value is None:
        normalized = {
            arm.arm_id: EMPTY_REQUEST_CUSTOMIZATION_DIGEST for arm in arms
        }
    else:
        if not isinstance(value, Mapping):
            raise TypeError("request_customization_digests must be a mapping or None")
        supplied_ids = set(value)
        if supplied_ids != arm_ids:
            missing = sorted(arm_ids.difference(supplied_ids))
            unexpected = sorted(
                str(item) for item in supplied_ids.difference(arm_ids)
            )
            raise ValueError(
                "request_customization_digests must cover every benchmark arm "
                f"exactly; missing={missing}, unexpected={unexpected}"
            )
        normalized = dict(value)
    for arm_id, digest in normalized.items():
        if (
            not isinstance(arm_id, str)
            or not arm_id
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError(
                "request_customization_digests must contain non-empty arm ids "
                "and lowercase SHA-256 digests"
            )
    if (
        comparison_mode == "single_method_setting_variation"
        and varied_setting != "serving_platform"
        and len(set(normalized.values())) > 1
    ):
        raise ValueError(
            "single_method_setting_variation requires invariant static request "
            "customizations unless serving_platform is varied"
        )
    return normalized


def _validate_comparable_decode_settings(
    baseline_extra_body: Mapping[str, Any],
    cache_extra_body: Mapping[str, Any],
    arm_extra_bodies: Mapping[str, Mapping[str, Any]],
    arms: Sequence[BenchmarkArm],
) -> None:
    for label, extra_body in (
        ("baseline_extra_body", baseline_extra_body),
        ("cache_extra_body", cache_extra_body),
        *(
            (f"arm_extra_bodies.{arm_id}", body)
            for arm_id, body in arm_extra_bodies.items()
        ),
    ):
        validate_arm_extra_body_contract(extra_body, label)
    settings = _active_decode_settings(
        baseline_extra_body,
        cache_extra_body,
        arm_extra_bodies,
        arms,
    )
    if settings and any(setting != settings[0] for setting in settings):
        raise ValueError(
            "comparable benchmark arms must use identical decode settings; "
            "method-specific request fields must not alter decoding"
        )


def validate_arm_extra_body_contract(
    extra_body: Mapping[str, Any],
    field_name: str,
) -> None:
    reserved = sorted(_RESERVED_ARM_EXTRA_BODY_FIELDS.intersection(extra_body))
    if reserved:
        raise ValueError(
            f"{field_name} must not override reserved request fields: "
            f"{', '.join(reserved)}"
        )
    custom_params = extra_body.get("custom_params")
    if isinstance(custom_params, Mapping) and "kv_transfer_params" in custom_params:
        raise ValueError(
            f"{field_name}.custom_params must not override reserved kv_transfer_params"
        )
    _validated_decode_settings(_decode_settings(extra_body), field_name)


def _common_decode_settings(
    baseline_extra_body: Mapping[str, Any],
    cache_extra_body: Mapping[str, Any],
    arm_extra_bodies: Mapping[str, Mapping[str, Any]],
    arms: Sequence[BenchmarkArm],
) -> Mapping[str, Any]:
    candidates = _active_decode_settings(
        baseline_extra_body,
        cache_extra_body,
        arm_extra_bodies,
        arms,
    )
    return next((candidate for candidate in candidates if candidate), {})


def _active_decode_settings(
    baseline_extra_body: Mapping[str, Any],
    cache_extra_body: Mapping[str, Any],
    arm_extra_bodies: Mapping[str, Mapping[str, Any]],
    arms: Sequence[BenchmarkArm],
) -> list[dict[str, Any]]:
    active_arms = tuple(arms) or default_benchmark_arms()
    return [
        _decode_settings(
            arm_extra_bodies.get(
                arm.arm_id,
                cache_extra_body if arm.uses_cache else baseline_extra_body,
            )
        )
        for arm in active_arms
    ]


def default_benchmark_arms() -> tuple[BenchmarkArm, ...]:
    return (baseline_prefill_arm(), document_kv_cache_arm())


def _validated_arm_ids(value: Any) -> tuple[str, ...]:
    if value in (None, ()):
        return ()
    if isinstance(value, str) or not isinstance(value, Sequence):
        raise ValueError("arm_ids must be a sequence of benchmark arm ids")
    arm_ids: list[str] = []
    for index, arm_id in enumerate(value):
        if not isinstance(arm_id, str) or not arm_id:
            raise ValueError(f"arm_ids[{index}] must be a non-empty string")
        arm_ids.append(arm_id)
    if len(set(arm_ids)) != len(arm_ids):
        raise ValueError(f"arm_ids must not contain duplicates: {arm_ids}")
    known_arm_ids = {arm.arm_id for arm in default_benchmark_arms()}
    unknown = sorted(set(arm_ids).difference(known_arm_ids))
    if unknown:
        raise ValueError(f"Unknown benchmark arm ids: {unknown}")
    return tuple(arm_ids)


def _benchmark_arms_for_ids(arm_ids: Sequence[str] = ()) -> tuple[BenchmarkArm, ...]:
    arms = default_benchmark_arms()
    if not arm_ids:
        return arms
    by_id = {arm.arm_id: arm for arm in arms}
    return tuple(by_id[arm_id] for arm_id in arm_ids)


def _build_default_benchmark_requests(
    suite: BenchmarkSuite,
    *,
    arms: Sequence[BenchmarkArm],
    repeats: int,
    shuffle: bool,
    seed: int | None,
    scorer_registry: DatasetScorerRegistry,
    allow_unscoped_cache_params: bool,
) -> list[BenchmarkEngineRequest]:
    requests: list[BenchmarkEngineRequest] = []
    for example in suite.examples:
        scorer = scorer_registry.get(example.dataset)
        prompt_parts = build_prompt_parts(example, scorer=scorer)
        arm_sequence = list(arms) * repeats
        if shuffle:
            random.Random(
                _example_seed(seed, example.dataset, example.example_id)
            ).shuffle(arm_sequence)
        repeat_indices_by_arm = {arm.arm_id: 0 for arm in arms}
        for arm in arm_sequence:
            repeat_indices_by_arm[arm.arm_id] += 1
            requests.append(
                _build_benchmark_engine_request(
                    suite,
                    example=example,
                    arm=arm,
                    prompt_parts=prompt_parts,
                    scorer=scorer,
                    repeat_index=repeat_indices_by_arm[arm.arm_id],
                    allow_unscoped_cache_params=allow_unscoped_cache_params,
                )
            )
    return requests


def _build_benchmark_engine_request(
    suite: BenchmarkSuite,
    *,
    example: BenchmarkExample,
    arm: BenchmarkArm,
    prompt_parts: BenchmarkPromptParts,
    scorer: DatasetScorer,
    repeat_index: int,
    allow_unscoped_cache_params: bool,
) -> BenchmarkEngineRequest:
    kv_transfer_params = _kv_transfer_params_for_arm(
        example,
        arm,
        allow_unscoped=allow_unscoped_cache_params,
    )
    return BenchmarkEngineRequest(
        suite_id=suite.suite_id,
        model_id=suite.model_id,
        hardware_target=suite.hardware_target,
        example=example,
        arm=arm,
        prompt_parts=prompt_parts,
        request_id=_request_id_for_arm(
            suite_id=suite.suite_id,
            example=example,
            arm=arm,
            repeat_index=repeat_index,
            kv_transfer_params=kv_transfer_params,
        ),
        kv_transfer_params=kv_transfer_params,
        repeat_index=repeat_index,
        **_physical_prompt_fields(example, arm, kv_transfer_params, scorer=scorer),
    )


def _physical_prompt_fields(
    example: BenchmarkExample,
    arm: BenchmarkArm,
    kv_transfer_params: Mapping[str, Any],
    *,
    scorer: DatasetScorer,
) -> dict[str, Any]:
    """Return the prompt a document-wrapping method's cache arm posts, if any.

    Each placeholder is one reserved token, so the served prompt holds the
    logical prompt's tokens plus the wrap's slots for every document.
    """

    if not arm.requires_cachet_handoff:
        return {}
    record = kv_transfer_params.get(DOCUMENT_KV_DOCUMENT_WRAP_PARAM)
    if record is None:
        if arm.cache_method and _method_wraps_documents(arm.cache_method):
            raise ValueError(
                f"arm {arm.arm_id!r} serves {arm.cache_method!r} handoffs, whose prompt wraps "
                f"each document, but {example.dataset}:{example.example_id} has no "
                f"{DOCUMENT_KV_DOCUMENT_WRAP_PARAM}"
            )
        return {}
    wrap = BenchmarkDocumentWrap.from_record(record)
    return {
        "physical_prompt_text": benchmark_served_prompt(example, scorer=scorer, wrap_document=wrap.wrap_text),
        "physical_prompt_added_tokens": (wrap.header_slots + wrap.trailer_slots) * len(example.documents),
    }


def _method_wraps_documents(method_id: str) -> bool:
    from document_kv_cache.methods import (
        PREAMBLE_AND_PER_DOCUMENT_HANDOFF_TOPOLOGY,
        default_method_registry,
    )

    try:
        method = default_method_registry().get(method_id)
    except KeyError:
        return False
    return method.handoff_topology == PREAMBLE_AND_PER_DOCUMENT_HANDOFF_TOPOLOGY


def run_benchmark_suite(
    suite: BenchmarkSuite,
    engines: Mapping[str, BenchmarkEngine],
    *,
    arms: Sequence[BenchmarkArm] = default_benchmark_arms(),
    repeats: int = 1,
    request_parallelism: int = 1,
    shuffle: bool = False,
    seed: int | None = None,
    isolate_arms: bool = True,
    interleave_examples: bool = False,
    prefix_cache_salt_mode: str = "static",
    warmups: int = 0,
    scorer_registry: DatasetScorerRegistry | None = None,
    manifest_context: BenchmarkManifestContext | None = None,
    evidence_policy: Literal["smoke", "canary", "publication"] = "smoke",
    reference_arm_id: str | None = None,
    method_registry: MethodRegistry | None = None,
    request_customization_digests: Mapping[str, str] | None = None,
    before_request: Callable[[BenchmarkEngineRequest], None] | None = None,
) -> BenchmarkRunResult:
    """Run every request of ``suite`` through ``engines`` and summarize the arms.

    ``before_request`` runs before each warmup and measured request is sent,
    outside the request's latency timings but inside its arm's execution window
    (and so its aggregate throughput); a failure there is recorded as that
    request's error.
    """

    if repeats <= 0:
        raise ValueError("repeats must be positive")
    _validate_positive_int(request_parallelism, "request_parallelism")
    if prefix_cache_salt_mode not in PREFIX_CACHE_SALT_MODES:
        raise ValueError("prefix_cache_salt_mode must be 'static' or 'per_request'")
    if type(warmups) is not int or warmups < 0:
        raise ValueError("warmups must be a non-negative integer")
    if evidence_policy not in {"smoke", "canary", "publication"}:
        raise ValueError("evidence_policy must be smoke, canary, or publication")
    for arm in arms:
        require_runnable_cachet_benchmark_arm(
            arm,
            registry=method_registry,
            allow_unidentified_smoke=evidence_policy == "smoke",
        )
    _validate_engine_mapping(arms, engines)
    resolved_context = manifest_context or BenchmarkManifestContext()
    resolved_request_customization_digests = (
        _validated_request_customization_digests(
            arms,
            request_customization_digests,
            comparison_mode=resolved_context.comparison_mode,
            varied_setting=resolved_context.varied_setting,
        )
    )
    requested_reference = reference_arm_id or resolved_context.reference_arm_id
    resolved_reference_arm_id = _resolve_reference_arm_id(
        arms,
        requested_reference,
        comparison_mode=resolved_context.comparison_mode,
    )
    _validate_comparison_design(
        arms,
        comparison_mode=resolved_context.comparison_mode,
        varied_setting=resolved_context.varied_setting,
        reference_arm_id=resolved_reference_arm_id,
    )
    _validate_example_arm_params(suite, arms)
    allow_unscoped_cache_params = (
        sum(1 for arm in arms if arm.requires_cachet_handoff) == 1
    )
    scorers = scorer_registry or quality_v2_scorer_registry()
    if not isinstance(scorers, DatasetScorerRegistry):
        raise TypeError("scorer_registry must be DatasetScorerRegistry")
    for dataset in suite.datasets:
        scorers.get(dataset)
    _validate_scorer_prompt_template_versions(
        suite,
        scorers,
        manifest_context=resolved_context,
    )
    if warmups:
        _run_benchmark_warmups(
            suite,
            arms,
            engines,
            scorers,
            warmups=warmups,
            allow_unscoped_cache_params=allow_unscoped_cache_params,
            before_request=before_request,
        )
    requests = _build_default_benchmark_requests(
        suite,
        arms=arms,
        repeats=repeats,
        shuffle=shuffle,
        seed=seed,
        scorer_registry=scorers,
        allow_unscoped_cache_params=allow_unscoped_cache_params,
    )
    # Example interleaving (opt-in): the loop above emits each example's repeats
    # contiguously, so a request_parallelism=N wave would hydrate the SAME document
    # set N times concurrently. Round-robin the requests across examples (per arm)
    # so each concurrent wave draws from distinct documents while every hydrate stays
    # honestly cold (page-cache eviction + per-request cache_salt). Order is otherwise
    # unchanged, so the set of measurements is identical to the grouped ordering.
    if interleave_examples:
        requests = _interleave_requests_by_example(requests)
    # Arm isolation (default): run each arm's requests as a separate concurrency
    # phase instead of interleaving all arms through one shared executor. Co-scheduling
    # the cache arm alongside the baseline arm makes cache-arm requests queue behind
    # baseline full-prefill requests on the shared serving engine, which inflates the
    # measured cache-arm TTFT and hides Cachet's real speedup. Isolating arms measures
    # each arm the way it would actually be deployed (one arm per server). The set of
    # measurements is identical; only the execution order/contention differs.
    if isolate_arms and len(arms) > 1:
        measurements = []
        execution_windows: list[BenchmarkExecutionWindow] = []
        requests_by_arm: dict[str, list[BenchmarkEngineRequest]] = {}
        for request in requests:
            requests_by_arm.setdefault(request.arm.arm_id, []).append(request)
        for arm in arms:
            arm_requests = requests_by_arm.get(arm.arm_id)
            if arm_requests:
                window_started_at = time.time()
                window_started = time.monotonic()
                arm_measurements = _run_requests(
                    arm_requests,
                    engines,
                    scorer_registry=scorers,
                    request_parallelism=request_parallelism,
                    before_request=before_request,
                )
                window_seconds = max(time.monotonic() - window_started, 1e-12)
                window_ended_at = time.time()
                measurements.extend(arm_measurements)
                execution_windows.append(
                    _execution_window(
                        arm.arm_id,
                        arm_measurements,
                        wall_seconds=window_seconds,
                        started_at_seconds=window_started_at,
                        ended_at_seconds=window_ended_at,
                    )
                )
    else:
        window_started_at = time.time()
        window_started = time.monotonic()
        measurements = _run_requests(
            requests,
            engines,
            scorer_registry=scorers,
            request_parallelism=request_parallelism,
            before_request=before_request,
        )
        window_seconds = max(time.monotonic() - window_started, 1e-12)
        window_ended_at = time.time()
        if len(arms) == 1:
            execution_windows = [
                _execution_window(
                    arms[0].arm_id,
                    measurements,
                    wall_seconds=window_seconds,
                    started_at_seconds=window_started_at,
                    ended_at_seconds=window_ended_at,
                )
            ]
        else:
            execution_windows = [
                _execution_window(
                    "all_arms",
                    measurements,
                    wall_seconds=window_seconds,
                    started_at_seconds=window_started_at,
                    ended_at_seconds=window_ended_at,
                )
            ]
    aggregate_throughput = {
        window.arm_id: window.aggregate_output_tokens_per_second
        for window in execution_windows
    }
    report_rows = tuple(
        replace(
            row,
            aggregate_output_tokens_per_second=aggregate_throughput.get(row.arm_id),
        )
        for row in summarize_measurements(measurements)
    )
    baseline_arm_id = resolved_reference_arm_id
    cache_arm_ids = tuple(arm.arm_id for arm in arms if arm.arm_id != baseline_arm_id)
    cache_arm_id = cache_arm_ids[0] if cache_arm_ids else CACHE_REUSE_ARM
    comparisons = tuple(
        comparison
        for candidate_arm_id in cache_arm_ids
        for comparison in compare_to_baseline(
            report_rows,
            baseline_arm_id=baseline_arm_id,
            cache_arm_id=candidate_arm_id,
        )
    )
    experiment_manifest = _build_experiment_manifest(
        suite,
        arms=arms,
        measurements=measurements,
        scorer_registry=scorers,
        context=resolved_context,
        request_parallelism=request_parallelism,
        repeats=repeats,
        warmups=warmups,
        isolate_arms=isolate_arms if len(arms) > 1 else True,
        shuffle=shuffle,
        seed=seed,
        interleave_examples=interleave_examples,
        baseline_arm_id=baseline_arm_id,
        request_customization_digests=(
            resolved_request_customization_digests
        ),
    )
    return BenchmarkRunResult(
        suite=suite,
        measurements=tuple(measurements),
        report_rows=report_rows,
        comparisons=comparisons,
        baseline_arm_id=baseline_arm_id,
        cache_arm_id=cache_arm_id,
        request_parallelism=request_parallelism,
        isolate_arms=isolate_arms if len(arms) > 1 else True,
        arms=tuple(arms),
        repeats=repeats,
        shuffle=shuffle,
        seed=seed,
        interleave_examples=interleave_examples,
        prefix_cache_salt_mode=prefix_cache_salt_mode,
        warmups=warmups,
        experiment_manifest=experiment_manifest,
        evidence_policy=evidence_policy,
        execution_windows=tuple(execution_windows),
        execution_isolation_mode=(
            "shared_process_sequential"
            if isolate_arms or len(arms) == 1
            else "shared_process_concurrent"
        ),
    )


def _execution_window(
    arm_id: str,
    measurements: Sequence[InferenceMeasurement],
    *,
    wall_seconds: float,
    started_at_seconds: float,
    ended_at_seconds: float,
) -> BenchmarkExecutionWindow:
    successful = tuple(measurement for measurement in measurements if measurement.ok)
    return BenchmarkExecutionWindow(
        arm_id=arm_id,
        wall_seconds=wall_seconds,
        completion_tokens=sum(
            measurement.completion_tokens for measurement in successful
        ),
        successful_requests=len(successful),
        started_at_seconds=started_at_seconds,
        ended_at_seconds=ended_at_seconds,
    )


def _validate_scorer_prompt_template_versions(
    suite: BenchmarkSuite,
    scorer_registry: DatasetScorerRegistry,
    *,
    manifest_context: BenchmarkManifestContext,
) -> None:
    declared = {
        scorer_registry.get(dataset).prompt_template_version
        for dataset in suite.datasets
        if scorer_registry.get(dataset).prompt_template_version
    }
    if len(declared) > 1:
        raise ValueError(
            "benchmark scorers must declare one shared prompt_template_version; "
            f"got {sorted(declared)}"
        )
    if declared and next(iter(declared)) != manifest_context.prompt_template_version:
        raise ValueError(
            "scorer prompt_template_version must match "
            "manifest_context.prompt_template_version"
        )


def run_openai_compatible_v1_benchmark(
    config: OpenAICompatibleBenchmarkConfig,
    *,
    engine_factory: OpenAICompatibleEngineFactory | None = None,
    method_registry: MethodRegistry | None = None,
) -> BenchmarkRunResult:
    if config.suite_contract != "v1":
        raise ValueError(
            "run_openai_compatible_v1_benchmark requires suite_contract='v1'"
        )
    return run_openai_compatible_benchmark(
        config,
        scorer_registry=quality_v2_scorer_registry(),
        engine_factory=engine_factory,
        method_registry=method_registry,
    )


def run_openai_compatible_benchmark(
    config: OpenAICompatibleBenchmarkConfig,
    *,
    scorer_registry: DatasetScorerRegistry,
    engine_factory: OpenAICompatibleEngineFactory | None = None,
    method_registry: MethodRegistry | None = None,
) -> BenchmarkRunResult:
    """Run the generalized OpenAI-compatible path with an explicit scorer registry."""

    if not isinstance(scorer_registry, DatasetScorerRegistry):
        raise TypeError("scorer_registry must be DatasetScorerRegistry")
    suite_loader = (
        load_v1_jsonl_suite if config.suite_contract == "v1" else load_jsonl_suite
    )
    suite = suite_loader(
        suite_id=config.suite_id,
        paths=config.dataset_paths,
        model_id=config.model_id,
        hardware_target=config.hardware_target,
        limit_per_dataset=config.limit_per_dataset,
    )
    factory = engine_factory or _openai_compatible_engine
    arms = config.arms or _benchmark_arms_for_ids(config.arm_ids)
    request_customization_digests = {
        arm.arm_id: _request_customization_digest(
            _effective_arm_extra_body(arm, config),
            dynamic_cache_salt=config.prefix_cache_salt_mode == "per_request",
        )
        for arm in arms
    }
    engines = {arm.arm_id: factory(arm, config) for arm in arms}
    return run_benchmark_suite(
        suite,
        engines,
        arms=arms,
        repeats=config.repeats,
        request_parallelism=config.request_parallelism,
        shuffle=config.shuffle,
        seed=config.seed,
        isolate_arms=config.isolate_arms,
        interleave_examples=config.interleave_examples,
        prefix_cache_salt_mode=config.prefix_cache_salt_mode,
        warmups=config.warmups,
        scorer_registry=scorer_registry,
        manifest_context=config.manifest_context,
        evidence_policy=config.evidence_policy,
        reference_arm_id=config.reference_arm_id or None,
        method_registry=method_registry,
        request_customization_digests=request_customization_digests,
        before_request=_page_cache_hook(config, suite, arms),
    )


def _page_cache_hook(
    config: OpenAICompatibleBenchmarkConfig,
    suite: BenchmarkSuite,
    arms: Sequence[BenchmarkArm],
) -> Callable[[BenchmarkEngineRequest], None] | None:
    if config.evict_page_cache_before_requests:
        return _PageCacheEvictor()
    if not config.warm_page_cache_before_requests:
        return None
    cache_arms = [arm for arm in arms if arm.requires_cachet_handoff]
    return _PageCacheWarmer(
        lambda: [
            path
            for arm in cache_arms
            for example in suite.examples
            for path in _loaded_payload_files(
                _kv_transfer_params_for_arm(example, arm, allow_unscoped=len(cache_arms) == 1)
            )
        ]
    )


class _PageCacheEvictor:
    """Drop each cache request's payload files from the OS page cache.

    The runner calls it just before a request is sent, outside the request's
    latency timings, so the cold read is measured without the eviction's cost.
    ``posix_fadvise`` cannot drop dirty pages, so the first call flushes them
    with ``os.sync()``. Eviction is best effort (a no-op without
    ``posix_fadvise``): the vLLM provider under
    ``DOCUMENT_KV_EVICT_PAGE_CACHE=external`` attests a read cold only when no
    page of the file it reads is resident.
    """

    def __init__(self) -> None:
        self._synced = False

    def __call__(self, request: BenchmarkEngineRequest) -> None:
        if not request.arm.requires_cachet_handoff:
            return
        paths = _request_payload_paths(request.kv_transfer_params)
        fadvise = getattr(os, "posix_fadvise", None)
        dontneed = getattr(os, "POSIX_FADV_DONTNEED", None)
        if fadvise is None or dontneed is None:
            return
        if not self._synced:
            os.sync()
            self._synced = True
        for path in paths:
            fd = os.open(path, os.O_RDONLY)
            try:
                fadvise(fd, 0, 0, dontneed)
            finally:
                os.close(fd)


def _request_payload_paths(kv_transfer_params: Mapping[str, Any]) -> tuple[Path, ...]:
    """Return a request's local payload file and the cold-load files beside it."""

    payload_uri = kv_transfer_params.get(DOCUMENT_KV_PAYLOAD_URI_PARAM)
    if not isinstance(payload_uri, str) or not payload_uri:
        record = kv_transfer_params.get(DOCUMENT_KV_HANDOFF_RECORD_PARAM)
        if record is None:
            handoff_json = kv_transfer_params.get(DOCUMENT_KV_HANDOFF_JSON_PARAM)
            if not isinstance(handoff_json, str) or not handoff_json:
                raise ValueError("cache request has no handoff to evict")
            record = json.loads(Path(handoff_json).read_text(encoding="utf-8"))
        payload_source = record.get("payload_source") if isinstance(record, Mapping) else None
        payload_uri = (
            payload_source.get("uri") if isinstance(payload_source, Mapping) else None
        )
        if not isinstance(payload_uri, str) or not payload_uri:
            raise ValueError("cache request handoff has no payload URI to evict")
    payload = local_path(payload_uri)
    if not payload.is_file():
        raise ValueError(f"cache request payload {payload} is not a local file")
    beside = (
        Path(f"{payload}{COLD_LOAD_SIDECAR_SUFFIX}"),
        Path(f"{payload}{LAYER_MAJOR_SUFFIX}"),
    )
    return (payload, *(path for path in beside if path.is_file()))


def _loaded_payload_files(kv_transfer_params: Mapping[str, Any]) -> tuple[Path, ...]:
    """Return the file a load of this request reads: its layer-major copy when it has one."""

    payload, *beside = _request_payload_paths(kv_transfer_params)
    shadows = tuple(path for path in beside if path.name.endswith(LAYER_MAJOR_SUFFIX))
    return shadows or (payload,)


class _PageCacheWarmer:
    """Keep the file each cache request loads resident in the OS page cache.

    The runner calls it just before a request is sent, outside the request's
    latency timings. The first call reads every file the suite's cache requests
    load, so no request waits on a first read from disk; every call then re-reads
    its own request's file if any page of it is gone. A load reads a request's
    layer-major copy when it has one and its payload otherwise. The vLLM provider
    under ``DOCUMENT_KV_EVICT_PAGE_CACHE=external`` records the residency it finds
    when each load begins.
    """

    def __init__(self, paths: Callable[[], Sequence[Path]]) -> None:
        self._paths: Callable[[], Sequence[Path]] | None = paths
        self._lock = threading.Lock()

    def __call__(self, request: BenchmarkEngineRequest) -> None:
        if not request.arm.requires_cachet_handoff:
            return
        with self._lock:
            if self._paths is not None:
                for path in dict.fromkeys(self._paths()):
                    _read_into_page_cache(path)
                self._paths = None
        for path in _loaded_payload_files(request.kv_transfer_params):
            if not _page_cache_resident(path):
                _read_into_page_cache(path)


def _read_into_page_cache(path: Path) -> None:
    buffer = bytearray(16 << 20)
    with path.open("rb", buffering=0) as handle:
        while handle.readinto(buffer):
            pass


_MINCORE_RESIDENT_BIT = bytes(value & 1 for value in range(256))


def _page_cache_resident(path: Path) -> bool:
    """Whether ``mincore`` reports every page of ``path`` resident; False when it cannot tell."""

    calls = _libc_page_cache_calls()
    if calls is None:
        return False
    libc_mmap, libc_munmap, libc_mincore = calls
    fd = os.open(path, os.O_RDONLY)
    try:
        size = os.fstat(fd).st_size
        if not size:
            return True
        pages = -(-size // mmap.PAGESIZE)
        address = libc_mmap(None, size, mmap.PROT_READ, mmap.MAP_SHARED, fd, 0)
        if address is None or address == ctypes.c_void_p(-1).value:
            return False
        try:
            vector = (ctypes.c_ubyte * pages)()
            if libc_mincore(address, size, vector) != 0:
                return False
            return bytes(vector).translate(_MINCORE_RESIDENT_BIT).count(1) == pages
        finally:
            libc_munmap(address, size)
    finally:
        os.close(fd)


@functools.lru_cache(maxsize=1)
def _libc_page_cache_calls() -> tuple[Any, Any, Any] | None:
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        libc_mmap = libc.mmap
        libc_munmap = libc.munmap
        libc_mincore = libc.mincore
    except (AttributeError, OSError):
        return None
    libc_mmap.restype = ctypes.c_void_p
    libc_mmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long)
    libc_munmap.restype = ctypes.c_int
    libc_munmap.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    libc_mincore.restype = ctypes.c_int
    libc_mincore.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.POINTER(ctypes.c_ubyte))
    return libc_mmap, libc_munmap, libc_mincore


def _interleave_requests_by_example(
    requests: Sequence[BenchmarkEngineRequest],
) -> list[BenchmarkEngineRequest]:
    """Round-robin requests across (arm, example) groups, preserving each group's order.

    Groups are keyed by ``(arm_id, dataset, example_id)`` and consumed cyclically, so
    consecutive requests come from distinct examples. Grouping preserves first-seen
    order and each group keeps its internal (repeat) order, so the result is a stable
    permutation of the input with identical membership.
    """
    groups: dict[tuple[str, str, str], list[BenchmarkEngineRequest]] = {}
    for request in requests:
        key = (request.arm.arm_id, request.example.dataset, request.example.example_id)
        groups.setdefault(key, []).append(request)
    interleaved: list[BenchmarkEngineRequest] = []
    for cohort in zip_longest(*groups.values()):
        interleaved.extend(request for request in cohort if request is not None)
    return interleaved


def _run_requests(
    requests: Sequence[BenchmarkEngineRequest],
    engines: Mapping[str, BenchmarkEngine],
    *,
    scorer_registry: DatasetScorerRegistry,
    request_parallelism: int,
    before_request: Callable[[BenchmarkEngineRequest], None] | None = None,
) -> list[InferenceMeasurement]:
    if request_parallelism == 1:
        return [
            _run_engine(
                request,
                engines[request.arm.arm_id],
                scorer_registry=scorer_registry,
                before_request=before_request,
            )
            for request in requests
        ]
    with ThreadPoolExecutor(max_workers=request_parallelism) as executor:
        return list(
            executor.map(
                lambda request: _run_engine(
                    request,
                    engines[request.arm.arm_id],
                    scorer_registry=scorer_registry,
                    before_request=before_request,
                ),
                requests,
            )
        )


def _run_engine(
    request: BenchmarkEngineRequest,
    engine: BenchmarkEngine,
    *,
    scorer_registry: DatasetScorerRegistry,
    before_request: Callable[[BenchmarkEngineRequest], None] | None = None,
) -> InferenceMeasurement:
    cache_method, artifact_id = _request_cache_identity(request)
    try:
        if before_request is not None:
            before_request(request)
        generation = engine.generate(request)
    except Exception as exc:  # pragma: no cover - exercised through tests with concrete exception type.
        return InferenceMeasurement(
            example_id=request.example.example_id,
            dataset=request.example.dataset,
            arm_id=request.arm.arm_id,
            prompt_tokens=0,
            completion_tokens=0,
            ttft_seconds=0.0,
            time_to_completion_seconds=0.0,
            output_text="",
            expected_answer=request.example.expected_answer,
            references=request.example.references,
            error=_exception_message(exc),
            metadata={"error_type": type(exc).__name__},
            cache_method=cache_method,
            artifact_id=artifact_id,
            variant_id=request.arm.variant_id,
            request_id=request.request_id or "",
            repeat_index=request.repeat_index,
        )
    scorer = scorer_registry.get(request.example.dataset)
    extraction, quality_scores = scorer.score_output(
        DatasetScoreContext(
            dataset=request.example.dataset,
            example_id=request.example.example_id,
            output_text=generation.output_text,
            references=request.example.references,
            metadata=request.example.metadata,
        )
    )
    metadata = dict(generation.metadata)
    metadata.update(
        {
            "logical_prompt_sha256": sha256(
                request.logical_prompt_text.encode("utf-8")
            ).hexdigest(),
            "runtime_prompt_sha256": sha256(
                request.runtime_prompt_text.encode("utf-8")
            ).hexdigest(),
            "physical_transform_id": request.arm.physical_transform_id,
            "physical_transform_version": request.arm.physical_transform_version,
        }
    )
    if extraction is not None:
        metadata.update(final_answer_measurement_metadata(extraction))
    niah_cell_id = request.example.metadata.get("niah_cell_id")
    if request.example.dataset == "niah" and niah_cell_id is not None:
        metadata["niah_cell_id"] = niah_cell_id
    return InferenceMeasurement(
        example_id=request.example.example_id,
        dataset=request.example.dataset,
        arm_id=request.arm.arm_id,
        prompt_tokens=generation.prompt_tokens,
        completion_tokens=generation.completion_tokens,
        ttft_seconds=generation.ttft_seconds,
        time_to_completion_seconds=generation.time_to_completion_seconds,
        output_text=generation.output_text,
        expected_answer=request.example.expected_answer,
        references=request.example.references,
        metadata=metadata,
        cache_method=cache_method,
        artifact_id=artifact_id,
        variant_id=request.arm.variant_id,
        request_id=request.request_id or "",
        repeat_index=request.repeat_index,
        scorer_id=scorer.scorer_id,
        scorer_version=scorer.version,
        quality_scores=quality_scores,
    )


def _run_benchmark_warmups(
    suite: BenchmarkSuite,
    arms: Sequence[BenchmarkArm],
    engines: Mapping[str, BenchmarkEngine],
    scorer_registry: DatasetScorerRegistry,
    *,
    warmups: int,
    allow_unscoped_cache_params: bool,
    before_request: Callable[[BenchmarkEngineRequest], None] | None = None,
) -> None:
    example = suite.examples[0]
    scorer = scorer_registry.get(example.dataset)
    prompt_parts = build_prompt_parts(example, scorer=scorer)
    for arm in arms:
        for warmup_index in range(1, warmups + 1):
            kv_transfer_params = _kv_transfer_params_for_arm(
                example,
                arm,
                allow_unscoped=allow_unscoped_cache_params,
            )
            request = BenchmarkEngineRequest(
                suite_id=f"{suite.suite_id}:warmup",
                model_id=suite.model_id,
                hardware_target=suite.hardware_target,
                example=example,
                arm=arm,
                prompt_parts=prompt_parts,
                request_id=_request_id_for_arm(
                    suite_id=f"{suite.suite_id}:warmup",
                    example=example,
                    arm=arm,
                    repeat_index=warmup_index,
                    kv_transfer_params=kv_transfer_params,
                ),
                kv_transfer_params=kv_transfer_params,
                repeat_index=warmup_index,
                **_physical_prompt_fields(example, arm, kv_transfer_params, scorer=scorer),
            )
            measurement = _run_engine(
                request,
                engines[arm.arm_id],
                scorer_registry=scorer_registry,
                before_request=before_request,
            )
            if not measurement.ok:
                raise RuntimeError(
                    f"warmup {warmup_index} for arm {arm.arm_id!r} failed: "
                    f"{measurement.error}"
                )


def _request_cache_identity(request: BenchmarkEngineRequest) -> tuple[str, str]:
    if not request.arm.uses_cache:
        return "", ""
    cache_method = request.kv_transfer_params.get(
        DOCUMENT_KV_CACHE_METHOD_PARAM,
        request.arm.cache_method,
    )
    artifact_id = request.kv_transfer_params.get(DOCUMENT_KV_ARTIFACT_ID_PARAM, "")
    if not isinstance(cache_method, str):
        raise ValueError(
            f"kv_transfer_params.{DOCUMENT_KV_CACHE_METHOD_PARAM} must be a string"
        )
    if not isinstance(artifact_id, str):
        raise ValueError(
            f"kv_transfer_params.{DOCUMENT_KV_ARTIFACT_ID_PARAM} must be a string"
        )
    if (
        request.arm.cache_method
        and cache_method
        and request.arm.cache_method != cache_method
    ):
        raise ValueError(
            f"Benchmark arm method {request.arm.cache_method!r} does not match "
            f"handoff method {cache_method!r}"
        )
    return cache_method, artifact_id


def _exception_message(exc: Exception) -> str:
    return str(exc) or type(exc).__name__


def _validate_generation_text(value: Any, field_name: str) -> None:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string")


def _validate_generation_non_negative_int(value: Any, field_name: str) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"{field_name} must be a non-negative integer")


def _validate_generation_non_negative_finite_number(
    value: Any, field_name: str
) -> None:
    if (
        not isinstance(value, (int, float))
        or isinstance(value, bool)
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{field_name} must be a non-negative finite number")


def _generation_metadata(metadata: Mapping[str, str]) -> Mapping[str, str]:
    if not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a mapping")
    normalized = {}
    for key, value in metadata.items():
        if not isinstance(key, str) or not key:
            raise ValueError("metadata keys must be non-empty strings")
        if not isinstance(value, str):
            raise ValueError(f"metadata.{key} must be a string")
        normalized[key] = value
    return MappingProxyType(normalized)


def _effective_arm_extra_body(
    arm: BenchmarkArm,
    config: OpenAICompatibleBenchmarkConfig,
) -> Mapping[str, Any]:
    return config.arm_extra_bodies.get(
        arm.arm_id,
        config.cache_extra_body if arm.uses_cache else config.baseline_extra_body,
    )


def _openai_compatible_engine(
    arm: BenchmarkArm, config: OpenAICompatibleBenchmarkConfig
) -> BenchmarkEngine:
    from document_kv_cache.openai_compatible import (  # Local import avoids an import cycle.
        OpenAICompatibleCompletionEngine,
        OpenAICompatibleEngineConfig,
    )

    default_base_url = (
        config.cache_base_url
        if arm.uses_cache and config.cache_base_url is not None
        else config.base_url
    )
    default_endpoint = (
        config.cache_endpoint
        if arm.uses_cache and config.cache_endpoint is not None
        else config.endpoint
    )
    base_url = config.arm_base_urls.get(arm.arm_id, default_base_url)
    endpoint = config.arm_endpoints.get(arm.arm_id, default_endpoint)
    prompt_text_mode: Literal["logical", "runtime"] = (
        "runtime" if arm.uses_cache and config.cache_runtime_prompt else "logical"
    )
    extra_body = dict(_effective_arm_extra_body(arm, config))
    if config.generation_seed is not None:
        configured_seed = extra_body.get("seed")
        if configured_seed is not None and configured_seed != config.generation_seed:
            raise ValueError(
                f"arm {arm.arm_id!r} extra_body seed conflicts with generation_seed"
            )
        extra_body["seed"] = config.generation_seed
    extra_body_factory = (
        _prefix_cache_salt_extra_body_factory(extra_body)
        if config.prefix_cache_salt_mode == "per_request"
        else None
    )
    return OpenAICompatibleCompletionEngine(
        OpenAICompatibleEngineConfig(
            base_url=_normalize_openai_base_url(base_url, endpoint=endpoint),
            endpoint=endpoint,
            api_key=config.api_key,
            timeout_seconds=config.timeout_seconds,
            max_tokens=config.max_tokens,
            temperature=config.temperature,
            stream=config.stream,
            model_id=config.model_id,
            prompt_text_mode=prompt_text_mode,
            prompt_token_accounting=config.prompt_token_accounting,
            extra_body=extra_body,
        ),
        extra_body_factory=extra_body_factory,
    )


_VLLM_CACHE_SALT_LIMIT = 128
_VLLM_CACHE_SALT_FORBIDDEN = ("@", "/", "\\", "\x00")


def _per_request_cache_salt_identity(
    *,
    base_cache_salt: str,
    suite_id: str,
    dataset: str,
    example_id: str,
    arm_id: str,
    repeat_index: int,
) -> str:
    return (
        f"{base_cache_salt}:{suite_id}:{dataset}:{example_id}:"
        f"{arm_id}:repeat-{repeat_index}"
    )


def _vllm_cache_salt(identity: str) -> str:
    """Return a prefix-cache salt vLLM 0.30.0 will accept.

    Salts that already fit the server rule stay unchanged. Longer identities,
    including publication example ids, keep the same isolation when sent as a
    fixed digest.
    """

    if 0 < len(identity) <= _VLLM_CACHE_SALT_LIMIT and not any(
        character in identity for character in _VLLM_CACHE_SALT_FORBIDDEN
    ):
        return identity
    salt = "cachet-h-" + sha256(identity.encode("utf-8")).hexdigest()
    if len(salt) > _VLLM_CACHE_SALT_LIMIT or any(
        character in salt for character in _VLLM_CACHE_SALT_FORBIDDEN
    ):
        raise RuntimeError("vLLM cache_salt encoding is not acceptable")
    return salt


def _prefix_cache_salt_extra_body_factory(
    base_extra_body: Mapping[str, Any],
) -> Callable[[BenchmarkEngineRequest], Mapping[str, Any]]:
    base_cache_salt = base_extra_body.get("cache_salt")
    if not isinstance(base_cache_salt, str) or not base_cache_salt:
        return lambda request: {}

    def extra_body(request: BenchmarkEngineRequest) -> Mapping[str, Any]:
        identity = _per_request_cache_salt_identity(
            base_cache_salt=base_cache_salt,
            suite_id=request.suite_id,
            dataset=request.example.dataset,
            example_id=request.example.example_id,
            arm_id=request.arm.arm_id,
            repeat_index=request.repeat_index,
        )
        return {"cache_salt": _vllm_cache_salt(identity)}

    return extra_body


def _normalize_openai_base_url(base_url: str, *, endpoint: str) -> str:
    stripped = base_url.rstrip("/")
    if endpoint == DEFAULT_OPENAI_COMPLETIONS_ENDPOINT and stripped.endswith("/v1"):
        return stripped[:-3]
    return stripped


def _validate_engine_mapping(
    arms: Sequence[BenchmarkArm], engines: Mapping[str, BenchmarkEngine]
) -> None:
    missing = [arm.arm_id for arm in arms if arm.arm_id not in engines]
    if missing:
        raise ValueError(f"Missing benchmark engines for arms: {missing}")
    arm_ids = [arm.arm_id for arm in arms]
    if len(set(arm_ids)) != len(arm_ids):
        raise ValueError(f"Duplicate benchmark arm ids: {arm_ids}")


def _validate_example_arm_params(
    suite: BenchmarkSuite,
    arms: Sequence[BenchmarkArm],
) -> None:
    arms_by_id = {arm.arm_id: arm for arm in arms}
    cache_arm_ids = {arm.arm_id for arm in arms if arm.requires_cachet_handoff}
    for example in suite.examples:
        unknown = set(example.arm_kv_transfer_params).difference(arms_by_id)
        if unknown:
            raise ValueError(
                f"example {example.dataset}:{example.example_id} has request params "
                f"for unknown arms: {sorted(unknown)}"
            )
        non_cache = {
            arm_id
            for arm_id in example.arm_kv_transfer_params
            if not arms_by_id[arm_id].requires_cachet_handoff
        }
        if non_cache:
            raise ValueError(
                f"example {example.dataset}:{example.example_id} assigns KV transfer "
                f"params to non-cache arms: {sorted(non_cache)}"
            )
        if len(cache_arm_ids) > 1:
            missing = cache_arm_ids.difference(example.arm_kv_transfer_params)
            if missing:
                raise ValueError(
                    f"example {example.dataset}:{example.example_id} must declare distinct "
                    f"arm_kv_transfer_params for every cache arm; missing {sorted(missing)}"
                )
        for arm_id, params in example.arm_kv_transfer_params.items():
            declared_method = params.get(DOCUMENT_KV_CACHE_METHOD_PARAM)
            expected_method = arms_by_id[arm_id].cache_method
            if declared_method is not None and declared_method != expected_method:
                raise ValueError(
                    f"example {example.dataset}:{example.example_id} arm {arm_id!r} "
                    f"declares cache method {declared_method!r}, expected "
                    f"{expected_method!r}"
                )
        if len(cache_arm_ids) == 1 and example.kv_transfer_params:
            arm_id = next(iter(cache_arm_ids))
            declared_method = example.kv_transfer_params.get(
                DOCUMENT_KV_CACHE_METHOD_PARAM
            )
            expected_method = arms_by_id[arm_id].cache_method
            if declared_method is not None and declared_method != expected_method:
                raise ValueError(
                    f"example {example.dataset}:{example.example_id} unscoped KV params "
                    f"declare cache method {declared_method!r}, expected "
                    f"{expected_method!r} for arm {arm_id!r}"
                )


def _request_id_for_arm(
    *,
    suite_id: str,
    example: BenchmarkExample,
    arm: BenchmarkArm,
    repeat_index: int,
    kv_transfer_params: Mapping[str, Any],
) -> str | None:
    if not arm.uses_cache:
        return None
    handoff_request_id = kv_transfer_params.get(DOCUMENT_KV_REQUEST_ID_PARAM)
    if handoff_request_id is None:
        return None
    if not isinstance(handoff_request_id, str) or not handoff_request_id:
        raise ValueError(
            f"kv_transfer_params.{DOCUMENT_KV_REQUEST_ID_PARAM} must be a non-empty string"
        )
    return (
        f"{suite_id}:"
        f"{example.dataset}:"
        f"{example.example_id}:"
        f"{arm.arm_id}:"
        f"repeat-{repeat_index}:"
        f"{handoff_request_id}"
    )


def _example_seed(seed: int | None, dataset: str, example_id: str) -> int:
    value = 0 if seed is None else seed
    for value_part in (dataset, "\0", example_id):
        for character in value_part:
            value = (value * 33 + ord(character)) & 0xFFFFFFFF
    return value


def main(argv: Sequence[str] | None = None) -> int:
    from document_kv_cache._benchmark_cli import main as _main

    return _main(argv)


def parse_benchmark_arm_specs(
    raw_specs: Sequence[Mapping[str, Any]],
    *,
    method_registry: MethodRegistry | None = None,
) -> tuple[
    tuple[BenchmarkArm, ...],
    Mapping[str, str],
    Mapping[str, str],
    Mapping[str, Mapping[str, Any]],
]:
    from document_kv_cache._benchmark_cli import (
        parse_benchmark_arm_specs as _parse_benchmark_arm_specs,
    )

    return _parse_benchmark_arm_specs(
        raw_specs,
        method_registry=method_registry,
    )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
