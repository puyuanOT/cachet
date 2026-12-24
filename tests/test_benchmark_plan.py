import json
import sys
from dataclasses import fields, replace
from pathlib import Path

import pytest

from document_kv_cache.benchmark_plan import (
    BenchmarkDatasetPath,
    BenchmarkPlanConfig,
    ENGINE_PROBE_TARGETS_RECORD_TYPE,
    ENGINE_PROBE_TARGETS_SCHEMA_VERSION,
    EngineProbePlanConfig,
    ReleaseBundlePlanConfig,
    ReleaseEvidencePlanConfig,
    StorageBenchmarkPlanConfig,
    benchmark_job_plan_to_record,
    build_v1_benchmark_plan,
    engine_probe_targets_to_record,
    main,
    write_engine_probe_targets_json,
    write_benchmark_job_plan_shell,
)
from document_kv_cache.benchmarks import SUPPORTED_V1_DATASETS
from document_kv_cache.databricks_engine_probe_job import (
    SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,
    VLLM_NATIVE_PROBE_DELEGATE_FACTORY,
    VLLM_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,
    read_databricks_engine_probe_targets_json,
)
from document_kv_cache.engine_adapters import ServingBackend
from document_kv_cache.native_probe_factories import SGLANG_NATIVE_PROBE_FACTORY, VLLM_NATIVE_PROBE_FACTORY
from document_kv_cache.probe_fixtures import DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES
from document_kv_cache.quality_v2 import (
    QUALITY_V2_MAX_TOKENS,
    QUALITY_V2_PROMPT_TEMPLATE_VERSION,
)
from document_kv_cache.release_bundle import _build_parser as build_release_bundle_parser
from document_kv_cache.release_evidence import _build_parser as build_release_evidence_parser
from sglang_kv_injection.sglang_dynamic_backend import DOCUMENT_KV_HICACHE_PROVIDER_FACTORY


REPO_ROOT = Path(__file__).resolve().parents[1]
SGLANG_TEST_PROVIDER_FACTORY = "sglang_runtime_provider:build_provider"


def dataset_paths(tmp_path):
    return tuple(
        BenchmarkDatasetPath(
            dataset=dataset,
            raw_jsonl=str(tmp_path / "raw" / f"{dataset}.jsonl"),
            prepared_jsonl=str(tmp_path / "prepared" / f"{dataset}.jsonl"),
        )
        for dataset in ("biography", "hotpotqa", "musique", "niah")
    )


def _v1_handoff_dataset_paths(tmp_path):
    return tuple(
        BenchmarkDatasetPath(
            dataset=dataset,
            raw_jsonl=str(tmp_path / "raw" / f"{dataset}.jsonl"),
            prepared_jsonl=str(tmp_path / "prepared" / f"{dataset}.jsonl"),
            handoff_manifest_json=str(tmp_path / "handoff-bundles" / f"{dataset}-manifest.json"),
            handoff_jsonl=str(tmp_path / "prepared" / f"{dataset}.handoffs.jsonl"),
        )
        for dataset in SUPPORTED_V1_DATASETS
    )


def planned_release_probe_cli_args(tmp_path):
    return [
        "--raw-dataset",
        f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
        "--prepared-dir",
        str(tmp_path / "prepared"),
        "--base-url",
        "http://localhost:8000",
        "--allow-partial",
        "--storage-benchmark-workspace-dir",
        "/local_disk0/cachet-storage-benchmark",
        "--storage-benchmark-output-json",
        str(tmp_path / "storage.json"),
        "--storage-benchmark-uc-volume-root",
        "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        "--engine-probe-handoff-json",
        f"vllm={tmp_path / 'vllm-handoff.json'}",
        "--engine-probe-factory",
        "vllm=vllm_probe:factory",
        "--engine-probe-output-json",
        f"vllm={tmp_path / 'vllm-probe.json'}",
        "--engine-probe-actions-output-json",
        f"vllm={tmp_path / 'vllm-actions.json'}",
        "--engine-probe-handoff-json",
        f"sglang={tmp_path / 'sglang-handoff.json'}",
        "--engine-probe-factory",
        "sglang=sglang_probe:factory",
        "--engine-probe-output-json",
        f"sglang={tmp_path / 'sglang-probe.json'}",
        "--engine-probe-actions-output-json",
        f"sglang={tmp_path / 'sglang-actions.json'}",
        "--engine-probe-sglang-runtime-preflight-output-json",
        f"sglang={tmp_path / 'sglang-runtime-preflight.json'}",
        "--engine-probe-sglang-runtime-preflight-launch-config-json",
        f"sglang={tmp_path / 'sglang-launch-config.json'}",
        "--release-evidence-output-json",
        str(tmp_path / "release-evidence.json"),
        "--evidence-policy",
        "publication",
    ]


def test_benchmark_plan_config_keeps_native_probe_field_positional_compatibility():
    field_names = [field.name for field in fields(BenchmarkPlanConfig)]

    assert field_names.index("native_probe_factories_output_json") < field_names.index(
        "repository_hygiene_output_json"
    )
    assert field_names.index("repository_hygiene_output_json") < field_names.index(
        "github_governance_output_json"
    )
    assert field_names.index("github_governance_output_json") < field_names.index(
        "release_preflight_output_json"
    )
    assert field_names.index("canonical_model_id") > field_names.index(
        "engine_launch_config_sglang_provider_factory"
    )


def test_release_bundle_plan_config_keeps_existing_optional_field_positional_compatibility():
    field_names = [field.name for field in fields(ReleaseBundlePlanConfig)]

    assert field_names.index("requirements_matrix_md") > field_names.index("require_complete_v1")
    assert field_names.index("compatibility_benchmark_jsons") > field_names.index(
        "engine_launch_config_jsons"
    )
    assert field_names.index("compatibility_databricks_run_status_jsons") > field_names.index(
        "compatibility_benchmark_jsons"
    )


def test_main_help_describes_provider_backed_vllm_builtin_probe_path(capsys):
    with pytest.raises(SystemExit) as exc_info:
        main(["--help"])

    output = capsys.readouterr().out
    normalized_output = " ".join(output.split())

    assert exc_info.value.code == 0
    assert "vLLM path can use Cachet's provider-backed delegate" in normalized_output
    assert "SGLang can use Cachet's provider-backed HiCache delegate" in normalized_output
    assert "fail closed until a backend-native block-manager adapter is available" not in normalized_output


def release_action_jsons(tmp_path):
    return (
        str(tmp_path / "vllm-actions.json"),
        str(tmp_path / "sglang-actions.json"),
    )


def _parameter_values(parameters, flag):
    return [parameters[index + 1] for index, value in enumerate(parameters[:-1]) if value == flag]


def databricks_run_status_jsons(tmp_path):
    return (
        str(tmp_path / "databricks-run-status-benchmark.json"),
        str(tmp_path / "databricks-run-status-storage.json"),
        str(tmp_path / "databricks-run-status-engine-probe.json"),
    )


def strict_release_bundle_plan_config(tmp_path, *, bundle_overrides=None, config_overrides=None):
    bundle_values = {
        "output_dir": str(tmp_path / "release-bundle"),
        "output_json": str(tmp_path / "release-bundle-manifest.json"),
        "preflight_json": str(tmp_path / "release-inputs.json"),
        "plan_execution_jsons": (str(tmp_path / "plan-execution.json"),),
        "databricks_run_status_jsons": databricks_run_status_jsons(tmp_path),
        "package_wheel": str(tmp_path / "dist" / "cachet_kv-0.3.1-py3-none-any.whl"),
        "pr_evidence_jsons": (str(tmp_path / "pr-evidence.json"),),
        "requirements_matrix_md": str(tmp_path / "v1-requirements-matrix.md"),
        "github_governance_json": str(tmp_path / "github-governance.json"),
        "repository_hygiene_json": str(tmp_path / "repository-hygiene.json"),
        "native_probe_factories_jsons": (str(tmp_path / "native-probe-factories.json"),),
        "engine_launch_config_jsons": (
            str(tmp_path / "vllm-launch-config.json"),
            str(tmp_path / "sglang-launch-config.json"),
        ),
        "sglang_live_v1_benchmark_jsons": (str(tmp_path / "sglang-live-v1-benchmark.json"),),
        "require_complete_v1": True,
    }
    if bundle_overrides is not None:
        bundle_values.update(bundle_overrides)

    config_values = {
        "suite_id": "v1-g6-l4",
        "dataset_paths": dataset_paths(tmp_path),
        "base_url": "http://localhost:8000",
        "benchmark_output_json": str(tmp_path / "results.json"),
        "evidence_policy": "publication",
        "storage_benchmark": StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        "release_evidence": ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
            benchmark_evidence_gate_json=str(tmp_path / "evidence-gate.json"),
        ),
        "release_bundle": ReleaseBundlePlanConfig(**bundle_values),
    }
    if config_overrides is not None:
        config_values.update(config_overrides)
    return BenchmarkPlanConfig(**config_values)


def test_build_v1_benchmark_plan_prepares_all_datasets_then_runs_benchmark(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        cache_base_url="http://cache:8000",
        cache_runtime_prompt=True,
        limit_per_dataset=5,
        benchmark_output_json=str(tmp_path / "results.json"),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)

    assert record["plan_version"] == "v1"
    assert record["model_id"] == "qwen3:4b-instruct"
    assert record["hardware_target"] == "aws-g6-l4"
    assert [command.name for command in plan.preparation_commands] == [
        "prepare-biography",
        "prepare-hotpotqa",
        "prepare-musique",
        "prepare-niah",
    ]
    assert plan.preparation_commands[0].argv[:4] == (
        "python",
        "-m",
        "document_kv_cache.dataset_prep",
        "--dataset",
    )
    assert "--limit" in plan.preparation_commands[0].argv
    assert plan.benchmark_command.name == "run-benchmark"
    assert "--cache-base-url" in plan.benchmark_command.argv
    assert "--cache-runtime-prompt" in plan.benchmark_command.argv
    assert "--dataset" in plan.benchmark_command.argv
    assert "biography=" + str(tmp_path / "prepared" / "biography.jsonl") in plan.benchmark_command.argv


def test_plan_propagates_n_way_arms_manifest_and_standalone_gate(tmp_path):
    baseline_spec = json.dumps(
        {
            "arm_id": "baseline",
            "uses_cache": False,
            "description": "baseline",
        },
        sort_keys=True,
    )
    cache_spec = json.dumps(
        {
            "arm_id": "vanilla",
            "uses_cache": True,
            "description": "vanilla",
            "cache_method": "vanilla_prefill",
            "connector_mode": "cachet",
            "implementation_kind": "cachet",
            "method_version": "2",
            "method_config_digest": "0" * 64,
            "physical_transform_id": "cachet.vanilla",
            "requires_cachet_handoff": True,
        },
        sort_keys=True,
    )
    arm_file = tmp_path / "upstream-arms.json"
    config = BenchmarkPlanConfig(
        suite_id="n-way-canary",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        benchmark_arm_specs_json=(baseline_spec, cache_spec),
        benchmark_arm_spec_json_files=(str(arm_file),),
        evidence_policy="canary",
        evidence_gate_output_json=str(tmp_path / "gate.json"),
        measurement_scopes=("latency", "quality"),
        repeats=2,
        request_parallelism=4,
        warmups=1,
        benchmark_seed=7,
        generation_seed=9,
        model_revision="model-revision",
        tokenizer_id="tokenizer",
        tokenizer_revision="tokenizer-revision",
        engine_id="vllm",
        engine_version="1",
        package_revisions=("vllm=1",),
        hardware_fingerprint="l4-node",
        runtime_id="dbr",
        runtime_version="15.4",
        storage_identity="nvme-layout",
        cache_state="cold",
    )

    plan = build_v1_benchmark_plan(config)
    argv = plan.benchmark_command.argv
    record = benchmark_job_plan_to_record(plan)

    assert _parameter_values(argv, "--arm-spec-json") == [baseline_spec, cache_spec]
    assert _parameter_values(argv, "--arm-spec-json-file") == [str(arm_file)]
    assert _parameter_values(argv, "--measurement-scope") == ["latency", "quality"]
    assert _parameter_values(argv, "--evidence-gate-output-json") == [str(tmp_path / "gate.json")]
    assert record["evidence_policy"] == "canary"
    assert record["experiment"]["request_parallelism"] == 4
    assert record["experiment"]["package_revisions"] == ["vllm=1"]


def test_plan_threads_complete_runtime_provenance_to_record_and_runner(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-provenance",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        model_revision="model-revision",
        canonical_model_id="Qwen/Qwen3-4B-Instruct-2507",
        tokenizer_id="Qwen/Qwen3-4B-Instruct-2507",
        tokenizer_revision="tokenizer-revision",
        lora_id="base",
        engine_id="vllm",
        engine_version="0.10.2",
        serving_platform="vllm",
        model_dtype="bfloat16",
        model_quantization="none",
        runtime_kv_dtype="bfloat16",
        layout_version="qwen3-v1",
        payload_axis_order="layer_kv_head_token_dim",
        block_size=16,
        key_position_encoding="pre_rope",
        rope_theta=1_000_000.0,
        rope_rotary_dim=128,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    argv = plan.benchmark_command.argv

    expected_experiment = {
        "measurement_scopes": ["latency", "quality"],
        "repeats": 1,
        "request_parallelism": 1,
        "warmups": 0,
        "evict_page_cache_before_requests": False,
        "shuffle": False,
        "benchmark_seed": None,
        "generation_seed": None,
        "interleave_examples": False,
        "isolate_arms": True,
        "prefix_cache_salt_mode": "static",
        "model_revision": "model-revision",
        "canonical_model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "tokenizer_id": "Qwen/Qwen3-4B-Instruct-2507",
        "tokenizer_revision": "tokenizer-revision",
        "lora_id": "base",
        "engine_id": "vllm",
        "engine_version": "0.10.2",
        "serving_platform": "vllm",
        "model_dtype": "bfloat16",
        "model_quantization": "none",
        "runtime_kv_dtype": "bfloat16",
        "layout_version": "qwen3-v1",
        "payload_axis_order": "layer_kv_head_token_dim",
        "block_size": 16,
        "key_position_encoding": "pre_rope",
        "rope_theta": 1_000_000.0,
        "rope_rotary_dim": 128,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
        "package_revisions": [],
        "prompt_template_version": QUALITY_V2_PROMPT_TEMPLATE_VERSION,
        "input_tokens_target": None,
        "max_output_tokens": QUALITY_V2_MAX_TOKENS,
        "hardware_fingerprint": "unresolved",
        "runtime_id": "unresolved",
        "runtime_version": "unresolved",
        "storage_identity": "unresolved",
        "cache_state": "unresolved",
        "complete_dataset_split": False,
        "comparison_mode": "methods_same_setting",
        "varied_setting": None,
        "reference_arm_id": None,
    }
    assert record["experiment"] == expected_experiment
    runner_expected = {
        key: expected_experiment[key]
        for key in (
            "canonical_model_id",
            "lora_id",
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
        )
    }
    for field_name, expected_value in runner_expected.items():
        flag = "--" + field_name.replace("_", "-")
        assert _parameter_values(argv, flag) == [str(expected_value)]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"rope_theta": 1_000_000.0}, "provided together"),
        ({"rope_rotary_dim": 128}, "provided together"),
        (
            {"rope_theta": 1_000_000.0, "rope_rotary_dim": 127},
            "positive even integer",
        ),
        (
            {"rope_theta": float("nan"), "rope_rotary_dim": 128},
            "positive number",
        ),
        ({"key_position_encoding": "pre_rope"}, "requires RoPE geometry"),
        ({"block_size": True}, "block_size must be a positive integer"),
        ({"tensor_parallel_size": 0}, "tensor_parallel_size must be a positive integer"),
    ],
)
def test_benchmark_plan_rejects_invalid_runtime_provenance(
    tmp_path, overrides, message
):
    values = {
        "suite_id": "v1-provenance",
        "dataset_paths": dataset_paths(tmp_path),
        "base_url": "http://localhost:8000",
        "benchmark_output_json": str(tmp_path / "results.json"),
        **overrides,
    }

    with pytest.raises(ValueError, match=message):
        BenchmarkPlanConfig(**values)


@pytest.mark.parametrize(
    "field_name",
    (
        "lora_id",
        "serving_platform",
        "model_dtype",
        "model_quantization",
        "runtime_kv_dtype",
        "layout_version",
        "payload_axis_order",
        "key_position_encoding",
    ),
)
def test_benchmark_plan_rejects_empty_runtime_provenance_strings(
    tmp_path, field_name
):
    values = {
        "suite_id": "v1-provenance",
        "dataset_paths": dataset_paths(tmp_path),
        "base_url": "http://localhost:8000",
        "benchmark_output_json": str(tmp_path / "results.json"),
        field_name: "",
    }

    with pytest.raises(ValueError, match=f"{field_name} must be non-empty"):
        BenchmarkPlanConfig(**values)


def test_benchmark_plan_rejects_non_string_canonical_model_id(tmp_path):
    with pytest.raises(ValueError, match="canonical_model_id must be a string"):
        BenchmarkPlanConfig(
            suite_id="v1-provenance",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            canonical_model_id=1,  # type: ignore[arg-type]
        )


def test_build_v1_benchmark_plan_enriches_configured_handoff_datasets(tmp_path):
    biography_handoff_jsonl = tmp_path / "prepared" / "biography.handoffs.jsonl"
    paths = (
        BenchmarkDatasetPath(
            dataset="biography",
            raw_jsonl=str(tmp_path / "raw" / "biography.jsonl"),
            prepared_jsonl=str(tmp_path / "prepared" / "biography.jsonl"),
            handoff_manifest_json=str(tmp_path / "handoffs" / "biography-manifest.json"),
            handoff_jsonl=str(biography_handoff_jsonl),
        ),
        *tuple(path for path in dataset_paths(tmp_path) if path.dataset != "biography"),
    )
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=paths,
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    enrich_command = plan.preparation_commands[1]

    assert [command.name for command in plan.preparation_commands] == [
        "prepare-biography",
        "enrich-biography-handoffs",
        "prepare-hotpotqa",
        "prepare-musique",
        "prepare-niah",
    ]
    assert enrich_command.argv == (
        "python",
        "-m",
        "document_kv_cache.benchmark_handoffs",
        "--dataset",
        "biography",
        "--input-jsonl",
        str(tmp_path / "prepared" / "biography.jsonl"),
        "--manifest-json",
        str(tmp_path / "handoffs" / "biography-manifest.json"),
        "--output-jsonl",
        str(biography_handoff_jsonl),
    )
    assert f"biography={biography_handoff_jsonl}" in plan.benchmark_command.argv
    assert f"hotpotqa={tmp_path / 'prepared' / 'hotpotqa.jsonl'}" in plan.benchmark_command.argv
    assert record["datasets"][0]["handoff_manifest_json"] == str(
        tmp_path / "handoffs" / "biography-manifest.json"
    )
    assert record["datasets"][0]["handoff_jsonl"] == str(biography_handoff_jsonl)
    assert record["datasets"][0]["benchmark_jsonl"] == str(biography_handoff_jsonl)
    assert record["datasets"][1]["handoff_manifest_json"] is None
    assert record["datasets"][1]["benchmark_jsonl"] == str(tmp_path / "prepared" / "hotpotqa.jsonl")


def test_build_v1_benchmark_plan_generates_handoff_bundles_before_enrichment(tmp_path):
    biography_handoff_jsonl = tmp_path / "prepared" / "biography.handoffs.jsonl"
    paths = (
        BenchmarkDatasetPath(
            dataset="biography",
            raw_jsonl=str(tmp_path / "raw" / "biography.jsonl"),
            prepared_jsonl=str(tmp_path / "prepared" / "biography.jsonl"),
            handoff_manifest_json=str(tmp_path / "handoffs" / "biography-manifest.json"),
            handoff_jsonl=str(biography_handoff_jsonl),
        ),
    )
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=paths,
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        require_all_v1_datasets=False,
        benchmark_handoff_generator_factory="my_runtime.kv_generator:create_generator",
        benchmark_handoff_output_dir=str(tmp_path / "handoff-bundles"),
        benchmark_handoff_backend="sglang",
        benchmark_handoff_sglang_hicache_page_size=16,
    )

    plan = build_v1_benchmark_plan(config)
    bundle_command = plan.preparation_commands[1]
    enrich_command = plan.preparation_commands[2]

    assert [command.name for command in plan.preparation_commands[:3]] == [
        "prepare-biography",
        "generate-biography-handoff-bundles",
        "enrich-biography-handoffs",
    ]
    assert bundle_command.argv == (
        "python",
        "-m",
        "document_kv_cache.benchmark_handoff_bundles",
        "--dataset",
        "biography",
        "--input-jsonl",
        str(tmp_path / "prepared" / "biography.jsonl"),
        "--output-dir",
        str(tmp_path / "handoff-bundles"),
        "--shard-uri",
        str(tmp_path / "handoff-bundles" / "biography" / "cachet-benchmark.kvpack"),
        "--output-manifest-json",
        str(tmp_path / "handoffs" / "biography-manifest.json"),
        "--generator-factory",
        "my_runtime.kv_generator:create_generator",
        "--backend",
        "sglang",
        "--model-id",
        "qwen3:4b-instruct",
        "--artifact-identity-output-json",
        str(tmp_path / "handoff-bundles" / "biography-artifact-identity.json"),
        "--sglang-hicache-page-size",
        "16",
    )
    assert enrich_command.name == "enrich-biography-handoffs"
    runner_argv = plan.benchmark_command.argv
    identity_index = runner_argv.index("--artifact-identity-json")
    assert runner_argv[identity_index + 1] == str(
        tmp_path / "handoff-bundles" / "biography-artifact-identity.json"
    )


def test_build_v1_benchmark_plan_forwards_vanilla_generation_provenance(tmp_path):
    paths = (
        BenchmarkDatasetPath(
            dataset="hotpotqa",
            raw_jsonl=str(tmp_path / "raw" / "hotpotqa.jsonl"),
            prepared_jsonl=str(tmp_path / "prepared" / "hotpotqa.jsonl"),
            handoff_manifest_json=str(tmp_path / "handoffs" / "hotpotqa-manifest.json"),
            handoff_jsonl=str(tmp_path / "prepared" / "hotpotqa.handoffs.jsonl"),
        ),
    )
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=paths,
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        require_all_v1_datasets=False,
        benchmark_handoff_generator_factory="my_runtime.kv_generator:create_generator",
        benchmark_handoff_output_dir=str(tmp_path / "handoff-bundles"),
        benchmark_handoff_cache_method="vanilla_prefill",
        benchmark_handoff_segment_per_document=True,
        benchmark_handoff_generator_version="5.24.0",
        model_revision="model-sha",
        tokenizer_id="Qwen/Qwen3-4B-Instruct-2507",
        tokenizer_revision="tokenizer-sha",
    )

    bundle_argv = build_v1_benchmark_plan(config).preparation_commands[1].argv

    assert bundle_argv[bundle_argv.index("--model-revision") + 1] == "model-sha"
    assert bundle_argv[bundle_argv.index("--tokenizer-id") + 1] == "Qwen/Qwen3-4B-Instruct-2507"
    assert bundle_argv[bundle_argv.index("--tokenizer-revision") + 1] == "tokenizer-sha"
    assert bundle_argv[bundle_argv.index("--generator-version") + 1] == "5.24.0"
    assert bundle_argv[bundle_argv.index("--cache-method") + 1] == "vanilla_prefill"
    assert "--segment-per-document" in bundle_argv


def test_benchmark_plan_config_rejects_handoff_method_options_without_generator(tmp_path):
    with pytest.raises(ValueError, match="require benchmark_handoff_generator_factory"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            benchmark_handoff_cache_method="vanilla_prefill",
        )


def test_benchmark_plan_config_rejects_unregistered_handoff_cache_method(tmp_path):
    with pytest.raises(KeyError):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=_v1_handoff_dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            benchmark_handoff_generator_factory="my_runtime.kv_generator:create_generator",
            benchmark_handoff_output_dir=str(tmp_path / "handoff-bundles"),
            benchmark_handoff_cache_method="not_a_method",
        )


def test_build_v1_benchmark_plan_isolated_arm_jobs_run_each_arm_then_merge(tmp_path):
    from document_kv_cache.benchmark_plan_executor import benchmark_plan_source_payload_to_record
    from document_kv_cache.benchmarks import baseline_prefill_arm, method_benchmark_arm
    from document_kv_cache.vllm_smoke import benchmark_arm_spec

    baseline_spec = json.dumps(benchmark_arm_spec(baseline_prefill_arm()))
    cache_spec = json.dumps(
        benchmark_arm_spec(method_benchmark_arm("vanilla_prefill", arm_id="document_kv_cache"))
    )
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=_v1_handoff_dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        evidence_gate_output_json=str(tmp_path / "gate.json"),
        evidence_policy="publication",
        benchmark_handoff_generator_factory="my_runtime.kv_generator:create_generator",
        benchmark_handoff_output_dir=str(tmp_path / "handoff-bundles"),
        cache_state_attestation_jsons=(str(tmp_path / "telemetry.jsonl"),),
        benchmark_arm_specs_json=(baseline_spec, cache_spec),
        runtime_id="databricks-run-1",
        isolated_arm_jobs=True,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    names = [command.name for command in plan.commands]
    baseline_argv = plan.arm_benchmark_commands[0].argv
    cache_argv = plan.arm_benchmark_commands[1].argv
    merge_argv = plan.benchmark_command.argv

    assert names[-3:] == [
        "run-benchmark-baseline_prefill",
        "run-benchmark-document_kv_cache",
        "merge-benchmark-arms",
    ]
    assert baseline_argv[baseline_argv.index("--runtime-id") + 1] == "databricks-run-1:baseline_prefill"
    assert cache_argv[cache_argv.index("--runtime-id") + 1] == "databricks-run-1:document_kv_cache"
    assert baseline_argv[baseline_argv.index("--output-json") + 1] == str(
        tmp_path / "results.baseline_prefill.json"
    )
    assert baseline_argv.count("--arm-spec-json") == 1
    assert baseline_argv[baseline_argv.index("--arm-spec-json") + 1] == baseline_spec
    for arm_argv in (baseline_argv, cache_argv):
        assert "--evidence-gate-output-json" not in arm_argv
        assert "--artifact-identity-json" not in arm_argv
        assert "--cache-state-attestation-json" not in arm_argv
        assert "--reference-arm-id" not in arm_argv
    assert merge_argv[:4] == ("python", "-m", "document_kv_cache.benchmark_runner", "merge-isolated")
    assert merge_argv[merge_argv.index("--reference-arm-id") + 1] == "baseline_prefill"
    assert merge_argv[merge_argv.index("--evidence-policy") + 1] == "publication"
    assert merge_argv[merge_argv.index("--output-json") + 1] == str(tmp_path / "results.json")
    assert merge_argv[merge_argv.index("--evidence-gate-output-json") + 1] == str(tmp_path / "gate.json")
    assert merge_argv[merge_argv.index("--cache-state-attestation-json") + 1] == str(
        tmp_path / "telemetry.jsonl"
    )
    assert merge_argv.count("--record-json") == 2
    assert merge_argv.count("--artifact-identity-json") == 4
    assert record["isolated_arm_jobs"] is True
    plan_source = benchmark_plan_source_payload_to_record(
        "plan.json",
        tmp_path / "plan.json",
        json.dumps(record).encode("utf-8"),
    )
    assert plan_source["benchmark_handoff_generation_datasets"] == list(SUPPORTED_V1_DATASETS)
    assert plan_source["benchmark_handoff_enrichment_datasets"] == list(SUPPORTED_V1_DATASETS)
    assert plan_source["command_count"] == len(plan.commands)
    with pytest.raises(ValueError, match="cannot be written as a shell script"):
        write_benchmark_job_plan_shell(plan, tmp_path / "plan.sh")
    assert not (tmp_path / "plan.sh").exists()


@pytest.mark.parametrize("isolated_arm_jobs", (False, True))
def test_plan_has_every_runner_evict_the_page_cache_before_requests(tmp_path, isolated_arm_jobs):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        runtime_id="databricks-run-1",
        isolated_arm_jobs=isolated_arm_jobs,
        evict_page_cache_before_requests=True,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    runners = plan.arm_benchmark_commands if isolated_arm_jobs else (plan.benchmark_command,)
    default_plan = build_v1_benchmark_plan(replace(config, evict_page_cache_before_requests=False))

    assert record["experiment"]["evict_page_cache_before_requests"] is True
    assert runners and all("--evict-page-cache-before-requests" in command.argv for command in runners)
    assert all(
        "--evict-page-cache-before-requests" not in command.argv for command in default_plan.commands
    )
    with pytest.raises(ValueError, match="evict_page_cache_before_requests must be a boolean"):
        replace(config, evict_page_cache_before_requests=1)


def test_plan_has_every_runner_warm_the_page_cache_and_records_it_only_when_set(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        runtime_id="databricks-run-1",
        isolated_arm_jobs=True,
        warm_page_cache_before_requests=True,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    cold = benchmark_job_plan_to_record(build_v1_benchmark_plan(replace(config, warm_page_cache_before_requests=False)))

    assert record["experiment"]["warm_page_cache_before_requests"] is True
    assert record["experiment"]["evict_page_cache_before_requests"] is False
    assert "warm_page_cache_before_requests" not in cold["experiment"]
    assert plan.arm_benchmark_commands and all(
        "--warm-page-cache-before-requests" in command.argv for command in plan.arm_benchmark_commands
    )
    with pytest.raises(ValueError, match="exclude each other"):
        replace(config, evict_page_cache_before_requests=True)


def test_plan_executor_accepts_warming_and_rejects_warming_with_eviction():
    from document_kv_cache.benchmark_plan_executor import _validate_experiment_record

    _validate_experiment_record({"warm_page_cache_before_requests": True})
    with pytest.raises(ValueError, match="must be a boolean"):
        _validate_experiment_record({"warm_page_cache_before_requests": 1})
    with pytest.raises(ValueError, match="cannot both evict and warm"):
        _validate_experiment_record({"evict_page_cache_before_requests": True, "warm_page_cache_before_requests": True})


def test_main_plans_runner_page_cache_eviction(capsys, tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            *(
                argument
                for dataset in SUPPORTED_V1_DATASETS
                for argument in ("--raw-dataset", f"{dataset}={tmp_path / 'raw' / f'{dataset}.jsonl'}")
            ),
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--benchmark-output-json",
            str(tmp_path / "results.json"),
            "--evict-page-cache-before-requests",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    assert exit_code == 0, capsys.readouterr().out
    record = json.loads(plan_json.read_text(encoding="utf-8"))
    assert record["experiment"]["evict_page_cache_before_requests"] is True
    (runner,) = [command for command in record["commands"] if command["name"] == "run-benchmark"]
    assert "--evict-page-cache-before-requests" in runner["argv"]


def test_main_rejects_plan_output_sh_for_isolated_arm_jobs(capsys, tmp_path):
    exit_code = main(
        [
            *(
                argument
                for dataset in SUPPORTED_V1_DATASETS
                for argument in ("--raw-dataset", f"{dataset}={tmp_path / 'raw' / f'{dataset}.jsonl'}")
            ),
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--benchmark-output-json",
            str(tmp_path / "results.json"),
            "--runtime-id",
            "databricks-run-1",
            "--isolated-arm-jobs",
            "--plan-output-json",
            str(tmp_path / "plan.json"),
            "--plan-output-sh",
            str(tmp_path / "plan.sh"),
        ]
    )

    record = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert "--plan-output-sh cannot be combined with --isolated-arm-jobs" in record["error"]
    assert not (tmp_path / "plan.json").exists()
    assert not (tmp_path / "plan.sh").exists()


def test_build_v1_benchmark_plan_isolated_arm_jobs_default_to_registered_arms(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results"),
        runtime_id="databricks-run-1",
        isolated_arm_jobs=True,
    )

    plan = build_v1_benchmark_plan(config)

    assert [command.argv[-2:] for command in plan.arm_benchmark_commands] == [
        ("--arm", "baseline_prefill"),
        ("--arm", "document_kv_cache"),
    ]
    assert plan.arm_benchmark_commands[0].argv[
        plan.arm_benchmark_commands[0].argv.index("--output-json") + 1
    ] == str(tmp_path / "results.baseline_prefill")


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({}, "resolved runtime_id"),
        ({"runtime_id": "run", "benchmark_arm_spec_json_files": ("arms.json",)}, "not arm-spec files"),
        (
            {
                "runtime_id": "run",
                "benchmark_arm_specs_json": (
                    json.dumps({"arm_id": "baseline_prefill", "uses_cache": False, "description": "baseline"}),
                ),
            },
            "at least two benchmark arms",
        ),
        ({"runtime_id": "run", "reference_arm_id": "missing"}, "must name a planned arm"),
    ),
)
def test_benchmark_plan_config_rejects_invalid_isolated_arm_jobs(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            isolated_arm_jobs=True,
            **overrides,
        )


def test_benchmark_dataset_path_rejects_incomplete_handoff_configuration(tmp_path):
    with pytest.raises(ValueError, match="configured together"):
        BenchmarkDatasetPath(
            dataset="biography",
            raw_jsonl=str(tmp_path / "raw" / "biography.jsonl"),
            prepared_jsonl=str(tmp_path / "prepared" / "biography.jsonl"),
            handoff_manifest_json=str(tmp_path / "handoffs" / "biography-manifest.json"),
        )


def test_benchmark_dataset_path_rejects_handoff_jsonl_overwriting_prepared_jsonl(tmp_path):
    prepared_jsonl = tmp_path / "prepared" / "biography.jsonl"
    with pytest.raises(ValueError, match="distinct from prepared_jsonl"):
        BenchmarkDatasetPath(
            dataset="biography",
            raw_jsonl=str(tmp_path / "raw" / "biography.jsonl"),
            prepared_jsonl=str(prepared_jsonl),
            handoff_manifest_json=str(tmp_path / "handoffs" / "biography-manifest.json"),
            handoff_jsonl=str(prepared_jsonl),
        )


def test_benchmark_plan_config_rejects_unsupported_v1_hardware_target(tmp_path):
    with pytest.raises(ValueError, match="Unsupported V1 hardware target"):
        BenchmarkPlanConfig(
            suite_id="v1",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            hardware_target="aws-g6e",
        )


@pytest.mark.parametrize("policy", ["smoke", "canary"])
def test_benchmark_plan_rejects_gated_release_evidence_without_publication_policy(tmp_path, policy):
    with pytest.raises(ValueError, match="requires evidence_policy 'publication'"):
        strict_release_bundle_plan_config(tmp_path, config_overrides={"evidence_policy": policy})


def test_main_rejects_release_evidence_under_default_smoke_policy(capsys, tmp_path):
    argv = planned_release_probe_cli_args(tmp_path)
    policy_index = argv.index("--evidence-policy")
    del argv[policy_index : policy_index + 2]

    exit_code = main([*argv, "--plan-output-json", str(tmp_path / "plan.json")])

    record = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert "requires evidence_policy 'publication'" in record["error"]
    assert not (tmp_path / "plan.json").exists()


def test_build_v1_benchmark_plan_can_append_storage_reader_benchmark(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json="/Volumes/catalog/schema/volume/storage-result.json",
            benchmark_id="storage-g6-l4",
            chunk_count=8,
            chunk_bytes=1024,
            repeats=3,
            parallelism=2,
            readers=("disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    storage_command = plan.post_benchmark_commands[0]

    assert [command.name for command in plan.commands][-2:] == ["run-benchmark", "run-storage-benchmark"]
    assert record["storage_benchmark_output_json"] == "/Volumes/catalog/schema/volume/storage-result.json"
    assert storage_command.argv[:3] == ("python", "-m", "document_kv_cache.storage_benchmark")
    assert "--workspace-dir" in storage_command.argv
    assert "/local_disk0/cachet-storage-benchmark" in storage_command.argv
    assert "--reader" in storage_command.argv
    assert "disk" in storage_command.argv
    assert "unity_catalog" in storage_command.argv
    assert "--uc-volume-root" in storage_command.argv
    assert "/Volumes/catalog/schema/volume/cachet-storage-benchmark" in storage_command.argv


def test_build_v1_benchmark_plan_can_append_release_evidence_validation(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        evidence_policy="publication",
        evidence_gate_output_json=str(tmp_path / "benchmark-gate.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
            benchmark_evidence_gate_json=str(tmp_path / "benchmark-gate.json"),
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    release_command = plan.post_benchmark_commands[-1]

    assert [command.name for command in plan.commands][-3:] == [
        "run-benchmark",
        "run-storage-benchmark",
        "validate-release-evidence",
    ]
    assert record["release_evidence_output_json"] == str(tmp_path / "release-evidence.json")
    assert record["release_storage_benchmark_json"] == str(tmp_path / "storage.json")
    assert record["release_engine_probe_jsons"] == [
        str(tmp_path / "vllm-probe.json"),
        str(tmp_path / "sglang-probe.json"),
    ]
    assert record["release_engine_actions_jsons"] == [
        str(tmp_path / "vllm-actions.json"),
        str(tmp_path / "sglang-actions.json"),
    ]
    assert release_command.argv[:3] == ("python", "-m", "document_kv_cache.release_evidence")
    assert release_command.argv[release_command.argv.index("--v1-benchmark-json") + 1] == str(
        tmp_path / "results.json"
    )
    assert release_command.argv[release_command.argv.index("--storage-benchmark-json") + 1] == str(
        tmp_path / "storage.json"
    )
    assert release_command.argv[release_command.argv.index("--output-json") + 1] == str(
        tmp_path / "release-evidence.json"
    )
    assert release_command.argv.count("--engine-probe-json") == 2
    assert release_command.argv.count("--engine-actions-json") == 2
    assert _parameter_values(
        plan.benchmark_command.argv, "--evidence-gate-output-json"
    ) == [str(tmp_path / "benchmark-gate.json")]
    assert _parameter_values(
        release_command.argv, "--benchmark-evidence-gate-json"
    ) == [str(tmp_path / "benchmark-gate.json")]
    assert str(tmp_path / "vllm-probe.json") in release_command.argv
    assert str(tmp_path / "sglang-probe.json") in release_command.argv
    assert str(tmp_path / "vllm-actions.json") in release_command.argv
    assert str(tmp_path / "sglang-actions.json") in release_command.argv


def _planned_release_evidence_argvs(commands):
    return {
        name: tuple(argv[3:])
        for name, argv in commands
        if tuple(argv[1:3]) == ("-m", "document_kv_cache.release_evidence")
    }


def test_planned_release_evidence_commands_parse_with_the_release_evidence_cli(tmp_path):
    plan_json = tmp_path / "plan.json"
    exit_code = main(
        [
            *planned_release_probe_cli_args(tmp_path),
            "--release-preflight-output-json",
            str(tmp_path / "release-inputs.json"),
            "--plan-output-json",
            str(plan_json),
        ]
    )
    cli_record = json.loads(plan_json.read_text(encoding="utf-8"))
    config_plan = build_v1_benchmark_plan(
        BenchmarkPlanConfig(
            evidence_policy="publication",
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            evidence_gate_output_json=str(tmp_path / "benchmark-gate.json"),
            release_preflight_output_json=str(tmp_path / "release-inputs.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("memory", "disk", "unity_catalog"),
                uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
                benchmark_evidence_gate_json=str(tmp_path / "benchmark-gate.json"),
            ),
        )
    )
    planned = [
        (
            cli_record["evidence_gate_output_json"],
            _planned_release_evidence_argvs(
                (command["name"], command["argv"]) for command in cli_record["commands"]
            ),
        ),
        (
            str(tmp_path / "benchmark-gate.json"),
            _planned_release_evidence_argvs(
                (command.name, command.argv) for command in config_plan.commands
            ),
        ),
    ]
    parser = build_release_evidence_parser()

    assert exit_code == 0
    for gate_json, argvs in planned:
        assert sorted(argvs) == ["preflight-release-evidence", "validate-release-evidence"]
        for argv in argvs.values():
            assert parser.parse_args(argv).benchmark_evidence_gate_json == gate_json


def test_planned_strict_release_bundle_command_parses_with_the_release_bundle_cli(tmp_path):
    bundle_command = build_v1_benchmark_plan(strict_release_bundle_plan_config(tmp_path)).post_benchmark_commands[-1]

    args = build_release_bundle_parser().parse_args(bundle_command.argv[3:])

    assert bundle_command.argv[:3] == ("python", "-m", "document_kv_cache.release_bundle")
    assert args.benchmark_evidence_gate_json == str(tmp_path / "evidence-gate.json")
    assert args.require_complete_v1 is True


def test_build_v1_benchmark_plan_can_append_release_bundle_after_release_evidence(tmp_path):
    config = BenchmarkPlanConfig(
        evidence_policy="publication",
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
            benchmark_evidence_gate_json=str(tmp_path / "evidence-gate.json"),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
            preflight_json=str(tmp_path / "release-inputs.json"),
            plan_execution_jsons=(str(tmp_path / "plan-execution.json"),),
            databricks_run_status_jsons=databricks_run_status_jsons(tmp_path),
            package_wheel=str(tmp_path / "dist" / "cachet_kv-0.3.1-py3-none-any.whl"),
            pr_evidence_jsons=(str(tmp_path / "pr-evidence.json"),),
            requirements_matrix_md=str(tmp_path / "v1-requirements-matrix.md"),
            github_governance_json=str(tmp_path / "github-governance.json"),
            repository_hygiene_json=str(tmp_path / "repository-hygiene.json"),
            native_probe_factories_jsons=(str(tmp_path / "native-probe-factories.json"),),
            engine_launch_config_jsons=(
                str(tmp_path / "vllm-launch-config.json"),
                str(tmp_path / "sglang-launch-config.json"),
            ),
            sglang_live_v1_benchmark_jsons=(str(tmp_path / "sglang-live-v1-benchmark.json"),),
            compatibility_benchmark_jsons=(str(tmp_path / "g5-v1-benchmark.json"),),
            compatibility_databricks_run_status_jsons=(str(tmp_path / "g5-run-status.json"),),
            overwrite=True,
            require_complete_v1=True,
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    bundle_command = plan.post_benchmark_commands[-1]

    assert [command.name for command in plan.commands][-4:] == [
        "run-benchmark",
        "run-storage-benchmark",
        "validate-release-evidence",
        "build-release-bundle",
    ]
    assert record["release_bundle_output_dir"] == str(tmp_path / "release-bundle")
    assert record["release_bundle_output_json"] == str(tmp_path / "release-bundle-manifest.json")
    assert record["release_bundle"] == {
        "databricks_run_status_jsons": [
            str(tmp_path / "databricks-run-status-benchmark.json"),
            str(tmp_path / "databricks-run-status-storage.json"),
            str(tmp_path / "databricks-run-status-engine-probe.json"),
        ],
        "compatibility_benchmark_jsons": [str(tmp_path / "g5-v1-benchmark.json")],
        "compatibility_databricks_run_status_jsons": [str(tmp_path / "g5-run-status.json")],
        "engine_probe_jsons": [
            str(tmp_path / "vllm-probe.json"),
            str(tmp_path / "sglang-probe.json"),
        ],
        "engine_actions_jsons": [
            str(tmp_path / "vllm-actions.json"),
            str(tmp_path / "sglang-actions.json"),
        ],
        "engine_launch_config_jsons": [
            str(tmp_path / "vllm-launch-config.json"),
            str(tmp_path / "sglang-launch-config.json"),
        ],
        "github_governance_json": str(tmp_path / "github-governance.json"),
        "native_probe_factories_jsons": [str(tmp_path / "native-probe-factories.json")],
        "output_dir": str(tmp_path / "release-bundle"),
        "output_json": str(tmp_path / "release-bundle-manifest.json"),
        "overwrite": True,
        "package_wheel": str(tmp_path / "dist" / "cachet_kv-0.3.1-py3-none-any.whl"),
        "plan_execution_jsons": [str(tmp_path / "plan-execution.json")],
        "preflight_json": str(tmp_path / "release-inputs.json"),
        "pr_evidence_jsons": [str(tmp_path / "pr-evidence.json")],
        "requirements_matrix_md": str(tmp_path / "v1-requirements-matrix.md"),
        "release_evidence_json": str(tmp_path / "release-evidence.json"),
        "repository_hygiene_json": str(tmp_path / "repository-hygiene.json"),
        "require_complete_v1": True,
        "sglang_live_v1_benchmark_jsons": [str(tmp_path / "sglang-live-v1-benchmark.json")],
        "storage_benchmark_json": str(tmp_path / "storage.json"),
        "v1_benchmark_json": str(tmp_path / "results.json"),
    }
    assert bundle_command.argv[:3] == ("python", "-m", "document_kv_cache.release_bundle")
    assert bundle_command.argv[bundle_command.argv.index("--release-evidence-json") + 1] == str(
        tmp_path / "release-evidence.json"
    )
    assert bundle_command.argv[bundle_command.argv.index("--output-dir") + 1] == str(tmp_path / "release-bundle")
    assert bundle_command.argv[bundle_command.argv.index("--output-json") + 1] == str(
        tmp_path / "release-bundle-manifest.json"
    )
    assert bundle_command.argv[bundle_command.argv.index("--benchmark-evidence-gate-json") + 1] == str(
        tmp_path / "evidence-gate.json"
    )
    assert bundle_command.argv[bundle_command.argv.index("--compatibility-benchmark-json") + 1] == str(
        tmp_path / "g5-v1-benchmark.json"
    )
    assert bundle_command.argv[
        bundle_command.argv.index("--compatibility-databricks-run-status-json") + 1
    ] == str(tmp_path / "g5-run-status.json")
    assert bundle_command.argv[bundle_command.argv.index("--sglang-live-v1-benchmark-json") + 1] == str(
        tmp_path / "sglang-live-v1-benchmark.json"
    )
    assert bundle_command.argv.count("--engine-probe-json") == 2
    assert bundle_command.argv.count("--engine-actions-json") == 2
    assert bundle_command.argv.count("--engine-launch-config-json") == 2
    assert bundle_command.argv[bundle_command.argv.index("--requirements-matrix-md") + 1] == str(
        tmp_path / "v1-requirements-matrix.md"
    )
    assert "--preflight-json" in bundle_command.argv
    assert "--plan-execution-json" in bundle_command.argv
    assert "--databricks-run-status-json" in bundle_command.argv
    assert "--package-wheel" in bundle_command.argv
    assert "--pr-evidence-json" in bundle_command.argv
    assert "--requirements-matrix-md" in bundle_command.argv
    assert "--github-governance-json" in bundle_command.argv
    assert "--repository-hygiene-json" in bundle_command.argv
    assert "--native-probe-factories-json" in bundle_command.argv
    assert "--require-complete-v1" in bundle_command.argv
    assert "--overwrite" in bundle_command.argv


def test_build_v1_benchmark_plan_omits_strict_release_bundle_flag_by_default(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    bundle_command = plan.post_benchmark_commands[-1]

    assert record["release_bundle"]["require_complete_v1"] is False
    assert "--require-complete-v1" not in bundle_command.argv


@pytest.mark.parametrize(
    ("bundle_overrides", "config_overrides", "expected_missing"),
    [
        ({"preflight_json": None}, None, "preflight sidecar"),
        (
            None,
            {
                "release_evidence": ReleaseEvidencePlanConfig(
                    output_json="release-evidence.json",
                    engine_probe_jsons=("vllm-probe.json", "sglang-probe.json"),
                    engine_actions_jsons=("vllm-actions.json", "sglang-actions.json"),
                )
            },
            "benchmark evidence gate sidecar",
        ),
        ({"plan_execution_jsons": ()}, None, "benchmark plan execution sidecar"),
        (
            {"databricks_run_status_jsons": ()},
            None,
            "exactly three distinct Databricks run-status sidecars",
        ),
        (
            {"databricks_run_status_jsons": ("databricks-run-status-benchmark.json",)},
            None,
            "exactly three distinct Databricks run-status sidecars",
        ),
        (
            {
                "databricks_run_status_jsons": (
                    "databricks-run-status-benchmark.json",
                    "databricks-run-status-storage.json",
                    "databricks-run-status-engine-probe.json",
                    "databricks-run-status-extra.json",
                )
            },
            None,
            "exactly three distinct Databricks run-status sidecars",
        ),
        (
            {
                "databricks_run_status_jsons": (
                    "databricks-run-status-benchmark.json",
                    "databricks-run-status-benchmark.json",
                    "databricks-run-status-engine-probe.json",
                )
            },
            None,
            "exactly three distinct Databricks run-status sidecars",
        ),
        ({"package_wheel": None}, None, "tested package wheel"),
        ({"pr_evidence_jsons": ()}, None, "PR evidence sidecar"),
        ({"requirements_matrix_md": None}, None, "V1 requirements matrix"),
        ({"github_governance_json": None}, None, "GitHub governance sidecar"),
        ({"repository_hygiene_json": None}, None, "repository hygiene sidecar"),
        ({"native_probe_factories_jsons": ()}, None, "native probe factory diagnostics sidecar"),
        ({"engine_launch_config_jsons": ()}, None, "vLLM/SGLang engine launch config sidecars"),
        ({"sglang_live_v1_benchmark_jsons": ()}, None, "SGLang live V1 benchmark sidecar"),
        (
            {"engine_launch_config_jsons": ("vllm-launch-config.json",)},
            None,
            "vLLM/SGLang engine launch config sidecars",
        ),
        (
            {
                "compatibility_benchmark_jsons": ("g5-v1-benchmark.json",),
                "compatibility_databricks_run_status_jsons": (),
            },
            None,
            "matching compatibility Databricks run-status sidecars for compatibility benchmarks",
        ),
    ],
)
def test_benchmark_plan_rejects_incomplete_strict_release_bundle(
    tmp_path,
    bundle_overrides,
    config_overrides,
    expected_missing,
):
    with pytest.raises(ValueError, match="strict V1 release bundle plans require") as error:
        strict_release_bundle_plan_config(
            tmp_path,
            bundle_overrides=bundle_overrides,
            config_overrides=config_overrides,
        )

    assert expected_missing in str(error.value)


def test_benchmark_plan_accepts_generated_strict_release_bundle_sidecars(tmp_path):
    config = strict_release_bundle_plan_config(
        tmp_path,
        bundle_overrides={
            "preflight_json": None,
            "github_governance_json": None,
            "repository_hygiene_json": None,
            "native_probe_factories_jsons": (),
        },
        config_overrides={
            "release_preflight_output_json": str(tmp_path / "release-inputs.json"),
            "github_governance_output_json": str(tmp_path / "github-governance.json"),
            "repository_hygiene_output_json": str(tmp_path / "repository-hygiene.json"),
            "native_probe_factories_output_json": str(tmp_path / "native-probe-factories.json"),
        },
    )

    record = benchmark_job_plan_to_record(build_v1_benchmark_plan(config))

    assert record["release_bundle"]["preflight_json"] == str(tmp_path / "release-inputs.json")
    assert record["release_bundle"]["github_governance_json"] == str(tmp_path / "github-governance.json")
    assert record["release_bundle"]["repository_hygiene_json"] == str(tmp_path / "repository-hygiene.json")
    assert record["release_bundle"]["native_probe_factories_jsons"] == [
        str(tmp_path / "native-probe-factories.json")
    ]


def test_build_v1_benchmark_plan_can_generate_and_bundle_github_governance(tmp_path):
    github_governance_json = str(tmp_path / "github-governance.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
        ),
        github_governance_output_json=github_governance_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    governance_command = next(command for command in plan.commands if command.name == "inspect-github-governance")
    bundle_command = plan.post_benchmark_commands[-1]

    assert [command.name for command in plan.commands][-5:] == [
        "run-benchmark",
        "run-storage-benchmark",
        "inspect-github-governance",
        "validate-release-evidence",
        "build-release-bundle",
    ]
    assert record["github_governance_output_json"] == github_governance_json
    assert record["release_bundle"]["github_governance_json"] == github_governance_json
    assert governance_command.argv == (
        "python",
        "-m",
        "document_kv_cache.github_governance",
        "--output-json",
        github_governance_json,
    )
    assert bundle_command.argv.count("--github-governance-json") == 1
    assert bundle_command.argv[bundle_command.argv.index("--github-governance-json") + 1] == (
        github_governance_json
    )


def test_build_v1_benchmark_plan_allows_equivalent_generated_github_governance_bundle_path(tmp_path):
    github_governance_json = str(tmp_path / "github-governance.json")
    equivalent_github_governance_json = str(tmp_path / "subdir" / ".." / "github-governance.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
            github_governance_json=equivalent_github_governance_json,
        ),
        github_governance_output_json=github_governance_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    bundle_command = plan.post_benchmark_commands[-1]

    assert record["release_bundle"]["github_governance_json"] == github_governance_json
    assert bundle_command.argv.count("--github-governance-json") == 1
    assert bundle_command.argv[bundle_command.argv.index("--github-governance-json") + 1] == (
        github_governance_json
    )


def test_benchmark_plan_rejects_conflicting_generated_github_governance_bundle_path(tmp_path):
    with pytest.raises(
        ValueError,
        match="release bundle github_governance_json must match github_governance_output_json",
    ):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("memory", "disk", "unity_catalog"),
                uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
            ),
            release_bundle=ReleaseBundlePlanConfig(
                output_dir=str(tmp_path / "release-bundle"),
                output_json=str(tmp_path / "release-bundle-manifest.json"),
                github_governance_json=str(tmp_path / "other-github-governance.json"),
            ),
            github_governance_output_json=str(tmp_path / "github-governance.json"),
        )


def test_build_v1_benchmark_plan_can_generate_and_bundle_repository_hygiene(tmp_path):
    repository_hygiene_json = str(tmp_path / "repository-hygiene.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
        ),
        repository_hygiene_output_json=repository_hygiene_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    hygiene_command = next(command for command in plan.commands if command.name == "inspect-repository-hygiene")
    bundle_command = plan.post_benchmark_commands[-1]

    assert [command.name for command in plan.commands][-5:] == [
        "run-benchmark",
        "run-storage-benchmark",
        "inspect-repository-hygiene",
        "validate-release-evidence",
        "build-release-bundle",
    ]
    assert record["repository_hygiene_output_json"] == repository_hygiene_json
    assert record["release_bundle"]["repository_hygiene_json"] == repository_hygiene_json
    assert hygiene_command.argv == (
        "python",
        "-m",
        "document_kv_cache.repository_hygiene",
        "--repository-root",
        ".",
        "--output-json",
        repository_hygiene_json,
    )
    assert bundle_command.argv.count("--repository-hygiene-json") == 1
    assert bundle_command.argv[bundle_command.argv.index("--repository-hygiene-json") + 1] == (
        repository_hygiene_json
    )


def test_build_v1_benchmark_plan_allows_equivalent_generated_repository_hygiene_bundle_path(tmp_path):
    repository_hygiene_json = str(tmp_path / "repository-hygiene.json")
    equivalent_repository_hygiene_json = str(tmp_path / "subdir" / ".." / "repository-hygiene.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
            repository_hygiene_json=equivalent_repository_hygiene_json,
        ),
        repository_hygiene_output_json=repository_hygiene_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    bundle_command = plan.post_benchmark_commands[-1]

    assert record["release_bundle"]["repository_hygiene_json"] == repository_hygiene_json
    assert bundle_command.argv.count("--repository-hygiene-json") == 1
    assert bundle_command.argv[bundle_command.argv.index("--repository-hygiene-json") + 1] == (
        repository_hygiene_json
    )


def test_benchmark_plan_rejects_conflicting_generated_repository_hygiene_bundle_path(tmp_path):
    with pytest.raises(
        ValueError,
        match="release bundle repository_hygiene_json must match repository_hygiene_output_json",
    ):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("memory", "disk", "unity_catalog"),
                uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
            ),
            release_bundle=ReleaseBundlePlanConfig(
                output_dir=str(tmp_path / "release-bundle"),
                output_json=str(tmp_path / "release-bundle-manifest.json"),
                repository_hygiene_json=str(tmp_path / "other-repository-hygiene.json"),
            ),
            repository_hygiene_output_json=str(tmp_path / "repository-hygiene.json"),
        )


def test_build_v1_benchmark_plan_can_generate_and_bundle_native_probe_factories(tmp_path):
    native_probe_factories_json = str(tmp_path / "native-probe-factories.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
        ),
        native_probe_factories_output_json=native_probe_factories_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    native_command = next(command for command in plan.commands if command.name == "inspect-native-probe-factories")
    bundle_command = plan.post_benchmark_commands[-1]

    assert [command.name for command in plan.commands][-5:] == [
        "run-benchmark",
        "run-storage-benchmark",
        "inspect-native-probe-factories",
        "validate-release-evidence",
        "build-release-bundle",
    ]
    assert record["native_probe_factories_output_json"] == native_probe_factories_json
    assert record["release_bundle"]["native_probe_factories_jsons"] == [native_probe_factories_json]
    assert native_command.argv == (
        "python",
        "-m",
        "document_kv_cache.native_probe_factories",
        "--output-json",
        native_probe_factories_json,
    )
    assert bundle_command.argv[bundle_command.argv.index("--native-probe-factories-json") + 1] == (
        native_probe_factories_json
    )


def test_build_v1_benchmark_plan_dedupes_equivalent_native_probe_factories_paths(tmp_path):
    native_probe_factories_json = str(tmp_path / "native-probe-factories.json")
    equivalent_native_probe_factories_json = str(tmp_path / "subdir" / ".." / "native-probe-factories.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
            native_probe_factories_jsons=(equivalent_native_probe_factories_json,),
        ),
        native_probe_factories_output_json=native_probe_factories_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    bundle_command = plan.post_benchmark_commands[-1]

    assert record["release_bundle"]["native_probe_factories_jsons"] == [native_probe_factories_json]
    assert bundle_command.argv.count("--native-probe-factories-json") == 1
    assert bundle_command.argv[bundle_command.argv.index("--native-probe-factories-json") + 1] == (
        native_probe_factories_json
    )


def test_build_v1_benchmark_plan_bundles_engine_probe_runtime_native_factories(tmp_path):
    vllm_native_factories_json = str(tmp_path / "vllm-native-probe-factories.json")
    sglang_native_factories_json = str(tmp_path / "sglang-native-probe-factories.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        engine_probes=(
            EngineProbePlanConfig(
                backend="vllm",
                handoff_json=str(tmp_path / "vllm-handoff.json"),
                probe_factory="vllm_probe:factory",
                output_json=str(tmp_path / "vllm-probe.json"),
                actions_output_json=str(tmp_path / "vllm-actions.json"),
                native_probe_factories_output_json=vllm_native_factories_json,
            ),
            EngineProbePlanConfig(
                backend="sglang",
                handoff_json=str(tmp_path / "sglang-handoff.json"),
                probe_factory="sglang_probe:factory",
                output_json=str(tmp_path / "sglang-probe.json"),
                actions_output_json=str(tmp_path / "sglang-actions.json"),
                native_probe_factories_output_json=sglang_native_factories_json,
            ),
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    bundle_command = plan.post_benchmark_commands[-1]

    assert "inspect-native-probe-factories" not in [command.name for command in plan.commands]
    assert record["release_bundle"]["native_probe_factories_jsons"] == [
        vllm_native_factories_json,
        sglang_native_factories_json,
    ]
    assert _parameter_values(bundle_command.argv, "--native-probe-factories-json") == [
        vllm_native_factories_json,
        sglang_native_factories_json,
    ]


def test_build_v1_benchmark_plan_can_run_planned_engine_probes_before_release_validation(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        engine_probes=(
            EngineProbePlanConfig(
                backend="vllm",
                handoff_json=str(tmp_path / "vllm-handoff.json"),
                probe_factory="vllm_probe:factory",
                output_json=str(tmp_path / "vllm-probe.json"),
                actions_output_json=str(tmp_path / "vllm-actions.json"),
                payload_uri=f"disk:{tmp_path / 'vllm.kv'}",
                metadata=("probe.source=plan",),
            ),
            EngineProbePlanConfig(
                backend="sglang",
                handoff_json=str(tmp_path / "sglang-handoff.json"),
                probe_factory="sglang_probe:factory",
                output_json=str(tmp_path / "sglang-probe.json"),
                actions_output_json=str(tmp_path / "sglang-actions.json"),
            ),
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    command_names = [command.name for command in plan.commands]
    vllm_command = plan.post_benchmark_commands[1]
    release_command = plan.post_benchmark_commands[-1]

    assert command_names[-4:] == [
        "run-storage-benchmark",
        "run-vllm-engine-probe",
        "run-sglang-engine-probe",
        "validate-release-evidence",
    ]
    assert record["planned_engine_probes"] == [
        {
            "allow_non_native_probe": False,
            "backend": "vllm",
            "engine_version": None,
            "handoff_json": str(tmp_path / "vllm-handoff.json"),
            "metadata": ["probe.source=plan"],
            "output_json": str(tmp_path / "vllm-probe.json"),
            "actions_output_json": str(tmp_path / "vllm-actions.json"),
            "payload_uri": f"disk:{tmp_path / 'vllm.kv'}",
            "probe_factory": "vllm_probe:factory",
        },
        {
            "allow_non_native_probe": False,
            "backend": "sglang",
            "engine_version": None,
            "handoff_json": str(tmp_path / "sglang-handoff.json"),
            "metadata": [],
            "output_json": str(tmp_path / "sglang-probe.json"),
            "actions_output_json": str(tmp_path / "sglang-actions.json"),
            "payload_uri": None,
            "probe_factory": "sglang_probe:factory",
        },
    ]
    assert record["release_engine_probe_jsons"] == [
        str(tmp_path / "vllm-probe.json"),
        str(tmp_path / "sglang-probe.json"),
    ]
    assert record["release_engine_actions_jsons"] == [
        str(tmp_path / "vllm-actions.json"),
        str(tmp_path / "sglang-actions.json"),
    ]
    assert vllm_command.argv[:3] == ("python", "-m", "document_kv_cache.engine_probe")
    assert "--expected-backend" in vllm_command.argv
    assert vllm_command.argv[vllm_command.argv.index("--expected-backend") + 1] == "vllm"
    assert "--payload-uri" in vllm_command.argv
    assert vllm_command.argv[vllm_command.argv.index("--actions-output-json") + 1] == str(
        tmp_path / "vllm-actions.json"
    )
    assert "--metadata" in vllm_command.argv
    assert release_command.argv.count("--engine-probe-json") == 2
    assert release_command.argv.count("--engine-actions-json") == 2
    assert str(tmp_path / "sglang-probe.json") in release_command.argv
    assert str(tmp_path / "vllm-probe.json") in release_command.argv
    assert str(tmp_path / "sglang-actions.json") in release_command.argv
    assert str(tmp_path / "vllm-actions.json") in release_command.argv


def test_build_v1_benchmark_plan_can_generate_fixture_before_planned_engine_probe(tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"
    handoff_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        engine_probes=(
            EngineProbePlanConfig(
                backend="vllm",
                handoff_json=str(handoff_json),
                probe_factory="vllm_probe:factory",
                output_json=str(tmp_path / "vllm-probe.json"),
                actions_output_json=str(tmp_path / "vllm-actions.json"),
                fixture_output_dir=str(fixture_dir),
                fixture_payload_mode="merged",
            ),
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    command_names = [command.name for command in plan.commands]
    fixture_command = plan.post_benchmark_commands[0]
    probe_command = plan.post_benchmark_commands[1]

    assert command_names[-2:] == [
        "write-vllm-engine-probe-fixture",
        "run-vllm-engine-probe",
    ]
    assert fixture_command.argv[:3] == ("python", "-m", "document_kv_cache.probe_fixtures")
    assert fixture_command.argv[fixture_command.argv.index("--output-dir") + 1] == str(fixture_dir)
    assert fixture_command.argv[fixture_command.argv.index("--backend") + 1] == "vllm"
    assert fixture_command.argv[fixture_command.argv.index("--payload-mode") + 1] == "merged"
    assert probe_command.argv[probe_command.argv.index("--handoff-json") + 1] == str(handoff_json)
    assert record["planned_engine_probes"][0]["fixture_output_dir"] == str(fixture_dir)
    assert record["planned_engine_probes"][0]["fixture_payload_mode"] == "merged"
    assert record["release_engine_probe_jsons"] == []
    assert record["release_engine_actions_jsons"] == []


def test_build_v1_benchmark_plan_derives_fixture_actions_output_json(tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"
    handoff_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]
    actions_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["actions"]
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        engine_probes=(
            EngineProbePlanConfig(
                backend="vllm",
                handoff_json=str(handoff_json),
                probe_factory="vllm_probe:factory",
                output_json=str(tmp_path / "vllm-probe.json"),
                fixture_output_dir=str(fixture_dir),
            ),
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    probe_command = next(command for command in plan.commands if command.name == "run-vllm-engine-probe")

    assert record["planned_engine_probes"][0]["actions_output_json"] == str(actions_json)
    assert "--actions-output-json" not in probe_command.argv


def test_engine_probe_plan_derives_vllm_preflight_layer_names_from_fixture(tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"
    handoff_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]
    layer_names_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["vllm_layer_names"]

    probe = EngineProbePlanConfig(
        backend="vllm",
        handoff_json=str(handoff_json),
        probe_factory="vllm_probe:factory",
        output_json=str(tmp_path / "vllm-probe.json"),
        fixture_output_dir=str(fixture_dir),
        vllm_runtime_preflight_output_json=str(fixture_dir / "vllm-runtime-preflight.json"),
    )

    assert probe.vllm_runtime_preflight_layer_names_json == str(layer_names_json)


def test_engine_probe_plan_rejects_programmatic_conflicting_fixture_layer_names(tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"
    handoff_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]

    with pytest.raises(ValueError, match="fixture layer-name path"):
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(handoff_json),
            probe_factory="vllm_probe:factory",
            output_json=str(tmp_path / "vllm-probe.json"),
            fixture_output_dir=str(fixture_dir),
            vllm_runtime_preflight_output_json=str(fixture_dir / "vllm-runtime-preflight.json"),
            vllm_runtime_preflight_layer_names_json=str(tmp_path / "manual-layer-names.json"),
        )


def test_engine_probe_plan_rejects_fixture_handoff_mismatch_for_programmatic_config(tmp_path):
    with pytest.raises(ValueError, match="derived fixture handoff path"):
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(tmp_path / "custom-handoff.json"),
            probe_factory="vllm_probe:factory",
            output_json=str(tmp_path / "vllm-probe.json"),
            fixture_output_dir=str(tmp_path / "vllm-fixture"),
        )


def test_benchmark_plan_rejects_fixture_child_output_path_collisions(tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"
    handoff_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]

    with pytest.raises(ValueError, match="fixture_handoff"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            engine_probes=(
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(handoff_json),
                    probe_factory="vllm_probe:factory",
                    output_json=str(handoff_json),
                    fixture_output_dir=str(fixture_dir),
                ),
            ),
        )


def test_benchmark_plan_does_not_treat_sglang_fixture_as_vllm_layer_name_writer(tmp_path):
    fixture_dir = tmp_path / "sglang-fixture"
    handoff_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]

    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["vllm_layer_names"]),
        engine_probes=(
            EngineProbePlanConfig(
                backend="sglang",
                handoff_json=str(handoff_json),
                probe_factory="sglang_probe:factory",
                output_json=str(tmp_path / "sglang-probe.json"),
                fixture_output_dir=str(fixture_dir),
            ),
        ),
    )

    assert config.benchmark_output_json.endswith("/vllm-layer-names.json")


def test_engine_probe_targets_record_can_feed_databricks_matrix_helper(tmp_path):
    vllm_fixture_dir = tmp_path / "vllm-fixture"
    vllm_fixture_handoff_json = vllm_fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]
    vllm_layer_names_json = vllm_fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["vllm_layer_names"]
    vllm_native_factories_json = tmp_path / "vllm-native-probe-factories.json"
    sglang_native_factories_json = tmp_path / "sglang-native-probe-factories.json"
    probes = (
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(vllm_fixture_handoff_json),
            probe_factory="vllm_probe:factory",
            output_json=str(tmp_path / "vllm-probe.json"),
            actions_output_json=str(tmp_path / "vllm-actions.json"),
            metadata=("probe.source=plan",),
            fixture_output_dir=str(vllm_fixture_dir),
            fixture_payload_mode="merged",
            vllm_runtime_preflight_output_json=str(tmp_path / "vllm-runtime-preflight.json"),
            vllm_runtime_preflight_layer_names_json=str(vllm_layer_names_json),
            native_probe_factories_output_json=str(vllm_native_factories_json),
        ),
        EngineProbePlanConfig(
            backend="sglang",
            handoff_json=str(tmp_path / "sglang-handoff.json"),
            probe_factory="sglang_probe:factory",
            output_json=str(tmp_path / "sglang-probe.json"),
            actions_output_json=str(tmp_path / "sglang-actions.json"),
            sglang_runtime_preflight_output_json=str(tmp_path / "sglang-runtime-preflight.json"),
            sglang_runtime_preflight_launch_config_json=str(tmp_path / "sglang-launch-config.json"),
            native_probe_factories_output_json=str(sglang_native_factories_json),
        ),
    )
    record = engine_probe_targets_to_record(probes, release_safe=True)

    assert record == {
        "record_type": ENGINE_PROBE_TARGETS_RECORD_TYPE,
        "schema_version": ENGINE_PROBE_TARGETS_SCHEMA_VERSION,
        "release_safe": True,
        "probes": [
            {
                "allow_non_native_probe": False,
                "backend": "vllm",
                "handoff_json": str(vllm_fixture_handoff_json),
                "metadata": ["probe.source=plan"],
                "output_json": str(tmp_path / "vllm-probe.json"),
                "actions_output_json": str(tmp_path / "vllm-actions.json"),
                "probe_factory": "vllm_probe:factory",
                "fixture_output_dir": str(vllm_fixture_dir),
                "fixture_payload_mode": "merged",
                "vllm_runtime_preflight_output_json": str(tmp_path / "vllm-runtime-preflight.json"),
                "vllm_runtime_preflight_layer_names_json": str(vllm_layer_names_json),
                "native_probe_factories_output_json": str(vllm_native_factories_json),
            },
            {
                "allow_non_native_probe": False,
                "backend": "sglang",
                "handoff_json": str(tmp_path / "sglang-handoff.json"),
                "metadata": [],
                "output_json": str(tmp_path / "sglang-probe.json"),
                "actions_output_json": str(tmp_path / "sglang-actions.json"),
                "probe_factory": "sglang_probe:factory",
                "sglang_runtime_preflight_output_json": str(tmp_path / "sglang-runtime-preflight.json"),
                "sglang_runtime_preflight_launch_config_json": str(tmp_path / "sglang-launch-config.json"),
                "native_probe_factories_output_json": str(sglang_native_factories_json),
            },
        ],
    }

    target_path = tmp_path / "engine-probe-targets.json"
    plan = build_v1_benchmark_plan(
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            engine_probes=probes,
        )
    )
    write_engine_probe_targets_json(plan, target_path, release_safe=True)

    targets = read_databricks_engine_probe_targets_json(target_path)
    assert [target.expected_backend for target in targets] == [ServingBackend.VLLM, ServingBackend.SGLANG]
    assert [target.actions_output_json for target in targets] == [
        str(tmp_path / "vllm-actions.json"),
        str(tmp_path / "sglang-actions.json"),
    ]
    assert targets[0].metadata == ("probe.source=plan",)
    assert targets[0].fixture_output_dir == str(vllm_fixture_dir)
    assert targets[0].fixture_payload_mode == "merged"
    assert targets[0].vllm_runtime_preflight_output_json == str(tmp_path / "vllm-runtime-preflight.json")
    assert targets[0].vllm_runtime_preflight_layer_names_json == str(vllm_layer_names_json)
    assert targets[0].native_probe_factories_output_json == str(vllm_native_factories_json)
    assert targets[1].sglang_runtime_preflight_output_json == str(tmp_path / "sglang-runtime-preflight.json")
    assert targets[1].sglang_runtime_preflight_launch_config_json == str(tmp_path / "sglang-launch-config.json")
    assert targets[1].native_probe_factories_output_json == str(sglang_native_factories_json)


def test_engine_probe_targets_release_safe_rejects_debug_or_incomplete_planned_probes(tmp_path):
    with pytest.raises(ValueError, match="exactly the release backends"):
        engine_probe_targets_to_record(
            (
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "vllm-handoff.json"),
                    probe_factory="vllm_probe:factory",
                    output_json=str(tmp_path / "vllm-probe.json"),
                ),
            ),
            release_safe=True,
        )

    with pytest.raises(ValueError, match="release_evidence cannot consume planned debug engine probes"):
        engine_probe_targets_to_record(
            (
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "vllm-handoff.json"),
                    probe_factory="vllm_probe:factory",
                    output_json=str(tmp_path / "vllm-probe.json"),
                    engine_version="debug-vllm",
                ),
                EngineProbePlanConfig(
                    backend="sglang",
                    handoff_json=str(tmp_path / "sglang-handoff.json"),
                    probe_factory="sglang_probe:factory",
                    output_json=str(tmp_path / "sglang-probe.json"),
                ),
            ),
            release_safe=True,
        )


def test_engine_probe_targets_release_safe_rejects_fixture_payload_mode_outside_contract(tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"

    with pytest.raises(ValueError, match="fixture_payload_mode.*'merged'"):
        engine_probe_targets_to_record(
            (
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]),
                    probe_factory="vllm_probe:factory",
                    output_json=str(tmp_path / "vllm-probe.json"),
                    actions_output_json=str(tmp_path / "vllm-actions.json"),
                    fixture_output_dir=str(fixture_dir),
                    native_probe_factories_output_json=str(tmp_path / "vllm-native-probe-factories.json"),
                ),
                EngineProbePlanConfig(
                    backend="sglang",
                    handoff_json=str(tmp_path / "sglang-handoff.json"),
                    probe_factory="sglang_probe:factory",
                    output_json=str(tmp_path / "sglang-probe.json"),
                    actions_output_json=str(tmp_path / "sglang-actions.json"),
                    sglang_runtime_preflight_output_json=str(tmp_path / "sglang-runtime-preflight.json"),
                    sglang_runtime_preflight_launch_config_json=str(tmp_path / "sglang-launch-config.json"),
                    native_probe_factories_output_json=str(tmp_path / "sglang-native-probe-factories.json"),
                ),
            ),
            release_safe=True,
        )


def test_engine_probe_targets_release_safe_requires_native_probe_factories_outputs(tmp_path):
    with pytest.raises(ValueError, match="native_probe_factories_output_json.*sglang.*vllm"):
        engine_probe_targets_to_record(
            (
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "vllm-handoff.json"),
                    probe_factory="vllm_probe:factory",
                    output_json=str(tmp_path / "vllm-probe.json"),
                    actions_output_json=str(tmp_path / "vllm-actions.json"),
                ),
                EngineProbePlanConfig(
                    backend="sglang",
                    handoff_json=str(tmp_path / "sglang-handoff.json"),
                    probe_factory="sglang_probe:factory",
                    output_json=str(tmp_path / "sglang-probe.json"),
                    actions_output_json=str(tmp_path / "sglang-actions.json"),
                ),
            ),
            release_safe=True,
        )


def test_engine_probe_targets_release_safe_requires_provider_backed_vllm_preflight(tmp_path):
    with pytest.raises(ValueError, match="provider-backed vLLM.*vllm_runtime_preflight_output_json"):
        engine_probe_targets_to_record(
            (
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "vllm-handoff.json"),
                    probe_factory=VLLM_NATIVE_PROBE_FACTORY,
                    output_json=str(tmp_path / "vllm-probe.json"),
                    actions_output_json=str(tmp_path / "vllm-actions.json"),
                    native_probe_delegate_factory=VLLM_NATIVE_PROBE_DELEGATE_FACTORY,
                    metadata=(VLLM_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,),
                    native_probe_factories_output_json=str(tmp_path / "vllm-native-probe-factories.json"),
                ),
                EngineProbePlanConfig(
                    backend="sglang",
                    handoff_json=str(tmp_path / "sglang-handoff.json"),
                    probe_factory=SGLANG_NATIVE_PROBE_FACTORY,
                    output_json=str(tmp_path / "sglang-probe.json"),
                    actions_output_json=str(tmp_path / "sglang-actions.json"),
                    native_probe_factories_output_json=str(tmp_path / "sglang-native-probe-factories.json"),
                ),
            ),
            release_safe=True,
        )


@pytest.mark.parametrize(
    ("backend", "delegate_factory", "expected_metadata_key"),
    [
        ("vllm", VLLM_NATIVE_PROBE_DELEGATE_FACTORY, "vllm_kv_injection.connector_factory"),
        (
            "sglang",
            "sglang_kv_injection.probe:build_native_connector_probe",
            "sglang_kv_injection.connector_factory",
        ),
    ],
)
def test_engine_probe_targets_release_safe_requires_known_delegate_connector_metadata(
    tmp_path,
    backend,
    delegate_factory,
    expected_metadata_key,
):
    probes = [
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(tmp_path / "vllm-handoff.json"),
            probe_factory=VLLM_NATIVE_PROBE_FACTORY,
            output_json=str(tmp_path / "vllm-probe.json"),
            actions_output_json=str(tmp_path / "vllm-actions.json"),
            vllm_runtime_preflight_output_json=str(tmp_path / "vllm-runtime-preflight.json"),
            vllm_runtime_preflight_layer_names_json=str(tmp_path / "vllm-layer-names.json"),
        ),
        EngineProbePlanConfig(
            backend="sglang",
            handoff_json=str(tmp_path / "sglang-handoff.json"),
            probe_factory=SGLANG_NATIVE_PROBE_FACTORY,
            output_json=str(tmp_path / "sglang-probe.json"),
            actions_output_json=str(tmp_path / "sglang-actions.json"),
        ),
    ]
    for index, probe in enumerate(probes):
        if probe.backend.value == backend:
            probes[index] = EngineProbePlanConfig(
                backend=probe.backend,
                handoff_json=probe.handoff_json,
                probe_factory=probe.probe_factory,
                output_json=probe.output_json,
                actions_output_json=probe.actions_output_json,
                native_probe_delegate_factory=delegate_factory,
                vllm_runtime_preflight_output_json=probe.vllm_runtime_preflight_output_json,
                vllm_runtime_preflight_layer_names_json=probe.vllm_runtime_preflight_layer_names_json,
            )

    with pytest.raises(ValueError, match=expected_metadata_key):
        engine_probe_targets_to_record(tuple(probes), release_safe=True)


def test_engine_probe_targets_release_safe_accepts_sglang_known_delegate_connector_metadata(tmp_path):
    record = engine_probe_targets_to_record(
        (
            EngineProbePlanConfig(
                backend="vllm",
                handoff_json=str(tmp_path / "vllm-handoff.json"),
                probe_factory=VLLM_NATIVE_PROBE_FACTORY,
                output_json=str(tmp_path / "vllm-probe.json"),
                actions_output_json=str(tmp_path / "vllm-actions.json"),
                vllm_runtime_preflight_output_json=str(tmp_path / "vllm-runtime-preflight.json"),
                vllm_runtime_preflight_layer_names_json=str(tmp_path / "vllm-layer-names.json"),
                native_probe_factories_output_json=str(tmp_path / "vllm-native-probe-factories.json"),
            ),
            EngineProbePlanConfig(
                backend="sglang",
                handoff_json=str(tmp_path / "sglang-handoff.json"),
                probe_factory=SGLANG_NATIVE_PROBE_FACTORY,
                output_json=str(tmp_path / "sglang-probe.json"),
                actions_output_json=str(tmp_path / "sglang-actions.json"),
                native_probe_delegate_factory="sglang_kv_injection.probe:build_native_connector_probe",
                metadata=(SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,),
                sglang_runtime_preflight_output_json=str(tmp_path / "sglang-runtime-preflight.json"),
                sglang_runtime_preflight_launch_config_json=str(tmp_path / "sglang-launch-config.json"),
                native_probe_factories_output_json=str(tmp_path / "sglang-native-probe-factories.json"),
            ),
        ),
        release_safe=True,
    )

    sglang_target = next(probe for probe in record["probes"] if probe["backend"] == "sglang")
    assert sglang_target["native_probe_delegate_factory"] == "sglang_kv_injection.probe:build_native_connector_probe"
    assert sglang_target["metadata"] == [SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA]
    assert sglang_target["sglang_runtime_preflight_output_json"] == str(
        tmp_path / "sglang-runtime-preflight.json"
    )
    assert sglang_target["sglang_runtime_preflight_launch_config_json"] == str(
        tmp_path / "sglang-launch-config.json"
    )


@pytest.mark.parametrize(
    ("backend", "delegate_factory", "metadata"),
    [
        (
            "vllm",
            VLLM_NATIVE_PROBE_DELEGATE_FACTORY,
            "vllm_kv_injection.connector_factory=module:factory",
        ),
        (
            "vllm",
            VLLM_NATIVE_PROBE_DELEGATE_FACTORY,
            "vllm_kv_injection.connector_factory=module:factory ",
        ),
        (
            "vllm",
            VLLM_NATIVE_PROBE_DELEGATE_FACTORY,
            "vllm_kv_injection.connector_factory=company_vllm_patch_probe",
        ),
        (
            "sglang",
            "sglang_kv_injection.probe:build_native_connector_probe",
            "sglang_kv_injection.connector_factory=module:factory",
        ),
        (
            "sglang",
            "sglang_kv_injection.probe:build_native_connector_probe",
            "sglang_kv_injection.connector_factory=module:factory ",
        ),
        (
            "sglang",
            "sglang_kv_injection.probe:build_native_connector_probe",
            "sglang_kv_injection.connector_factory=company_sglang_patch_probe",
        ),
    ],
)
def test_engine_probe_targets_release_safe_rejects_placeholder_connector_factory_metadata(
    tmp_path,
    backend,
    delegate_factory,
    metadata,
):
    probes = [
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(tmp_path / "vllm-handoff.json"),
            probe_factory=VLLM_NATIVE_PROBE_FACTORY,
            output_json=str(tmp_path / "vllm-probe.json"),
            actions_output_json=str(tmp_path / "vllm-actions.json"),
            vllm_runtime_preflight_output_json=str(tmp_path / "vllm-runtime-preflight.json"),
            vllm_runtime_preflight_layer_names_json=str(tmp_path / "vllm-layer-names.json"),
        ),
        EngineProbePlanConfig(
            backend="sglang",
            handoff_json=str(tmp_path / "sglang-handoff.json"),
            probe_factory=SGLANG_NATIVE_PROBE_FACTORY,
            output_json=str(tmp_path / "sglang-probe.json"),
            actions_output_json=str(tmp_path / "sglang-actions.json"),
        ),
    ]
    for index, probe in enumerate(probes):
        if probe.backend.value == backend:
            probes[index] = EngineProbePlanConfig(
                backend=probe.backend,
                handoff_json=probe.handoff_json,
                probe_factory=probe.probe_factory,
                output_json=probe.output_json,
                actions_output_json=probe.actions_output_json,
                native_probe_delegate_factory=delegate_factory,
                metadata=(metadata,),
                vllm_runtime_preflight_output_json=probe.vllm_runtime_preflight_output_json,
                vllm_runtime_preflight_layer_names_json=probe.vllm_runtime_preflight_layer_names_json,
            )

    with pytest.raises(ValueError, match="real module:attribute connector factory"):
        engine_probe_targets_to_record(tuple(probes), release_safe=True)


def test_engine_probe_targets_release_safe_rejects_known_delegate_backend_mismatch(tmp_path):
    with pytest.raises(ValueError, match="is for sglang, but backend is vllm"):
        engine_probe_targets_to_record(
            (
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "vllm-handoff.json"),
                    probe_factory=VLLM_NATIVE_PROBE_FACTORY,
                    output_json=str(tmp_path / "vllm-probe.json"),
                    actions_output_json=str(tmp_path / "vllm-actions.json"),
                    native_probe_delegate_factory="sglang_kv_injection.probe:build_native_connector_probe",
                    metadata=("sglang_kv_injection.connector_factory=company_sglang_patch.probe:build_connector",),
                    vllm_runtime_preflight_output_json=str(tmp_path / "vllm-runtime-preflight.json"),
                    vllm_runtime_preflight_layer_names_json=str(tmp_path / "vllm-layer-names.json"),
                ),
                EngineProbePlanConfig(
                    backend="sglang",
                    handoff_json=str(tmp_path / "sglang-handoff.json"),
                    probe_factory=SGLANG_NATIVE_PROBE_FACTORY,
                    output_json=str(tmp_path / "sglang-probe.json"),
                    actions_output_json=str(tmp_path / "sglang-actions.json"),
                ),
            ),
            release_safe=True,
        )


def test_engine_probe_plan_requires_vllm_runtime_preflight_paths_together(tmp_path):
    with pytest.raises(ValueError, match="requires both"):
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(tmp_path / "vllm-handoff.json"),
            probe_factory="vllm_probe:factory",
            output_json=str(tmp_path / "vllm-probe.json"),
            vllm_runtime_preflight_output_json=str(tmp_path / "vllm-runtime-preflight.json"),
        )


def test_engine_probe_plan_requires_sglang_runtime_preflight_paths_together(tmp_path):
    with pytest.raises(ValueError, match="requires both"):
        EngineProbePlanConfig(
            backend="sglang",
            handoff_json=str(tmp_path / "sglang-handoff.json"),
            probe_factory="sglang_probe:factory",
            output_json=str(tmp_path / "sglang-probe.json"),
            sglang_runtime_preflight_output_json=str(tmp_path / "sglang-runtime-preflight.json"),
        )


def test_engine_probe_plan_rejects_sglang_runtime_preflight_for_vllm(tmp_path):
    with pytest.raises(ValueError, match="only supported for backend sglang"):
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(tmp_path / "vllm-handoff.json"),
            probe_factory="vllm_probe:factory",
            output_json=str(tmp_path / "vllm-probe.json"),
            sglang_runtime_preflight_output_json=str(tmp_path / "vllm-runtime-preflight.json"),
            sglang_runtime_preflight_launch_config_json=str(tmp_path / "vllm-launch-config.json"),
        )


def test_engine_probe_plan_rejects_conflicting_fixture_derived_layer_names(capsys, tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-fixture-output-dir",
            f"vllm={fixture_dir}",
            "--engine-probe-factory",
            "vllm=vllm_probe:factory",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'vllm-probe.json'}",
            "--engine-probe-vllm-runtime-preflight-output-json",
            f"vllm={fixture_dir / 'vllm-runtime-preflight.json'}",
            "--engine-probe-vllm-runtime-preflight-layer-names-json",
            f"vllm={tmp_path / 'manual-layer-names.json'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert record["ok"] is False
    assert "fixture layer-name path" in record["error"]


def test_engine_probe_plan_rejects_vllm_runtime_preflight_for_sglang(tmp_path):
    with pytest.raises(ValueError, match="only supported for backend vllm"):
        EngineProbePlanConfig(
            backend="sglang",
            handoff_json=str(tmp_path / "sglang-handoff.json"),
            probe_factory="sglang_probe:factory",
            output_json=str(tmp_path / "sglang-probe.json"),
            vllm_runtime_preflight_output_json=str(tmp_path / "sglang-runtime-preflight.json"),
            vllm_runtime_preflight_layer_names_json=str(tmp_path / "sglang-layer-names.json"),
        )


def test_release_evidence_plan_can_use_existing_storage_benchmark_json(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
            storage_benchmark_json=str(tmp_path / "existing-storage.json"),
        ),
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    release_argv = plan.post_benchmark_commands[-1].argv

    assert record["release_storage_benchmark_json"] == str(tmp_path / "existing-storage.json")
    assert record["release_engine_actions_jsons"] == [
        str(tmp_path / "vllm-actions.json"),
        str(tmp_path / "sglang-actions.json"),
    ]
    assert release_argv[release_argv.index("--storage-benchmark-json") + 1] == str(
        tmp_path / "existing-storage.json"
    )
    assert release_argv.count("--engine-actions-json") == 2


def test_benchmark_plan_requires_storage_artifact_for_release_evidence(tmp_path):
    with pytest.raises(ValueError, match="release_evidence requires"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(str(tmp_path / "vllm-probe.json"),),
            ),
        )


def test_benchmark_plan_requires_explicit_release_probe_jsons_for_all_backends(tmp_path):
    with pytest.raises(ValueError, match="all release backends"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(str(tmp_path / "vllm-probe.json"),),
                engine_actions_jsons=release_action_jsons(tmp_path),
                storage_benchmark_json=str(tmp_path / "existing-storage.json"),
            ),
        )


def test_release_evidence_plan_rejects_duplicate_explicit_probe_jsons(tmp_path):
    with pytest.raises(ValueError, match="engine_probe_jsons entries must be distinct"):
        ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "probe.json"),
                str(tmp_path / "probe.json"),
            ),
            storage_benchmark_json=str(tmp_path / "storage.json"),
        )


def test_release_evidence_plan_rejects_equivalent_explicit_probe_json_paths(tmp_path):
    with pytest.raises(ValueError, match="engine_probe_jsons entries must be distinct"):
        ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "probe.json"),
                str(tmp_path / "subdir" / ".." / "probe.json"),
            ),
            storage_benchmark_json=str(tmp_path / "storage.json"),
        )


def test_release_evidence_plan_rejects_local_uri_alias_probe_json_paths(tmp_path):
    with pytest.raises(ValueError, match="engine_probe_jsons entries must be distinct"):
        ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "probe.json"),
                f"file:{tmp_path / 'probe.json'}",
            ),
            storage_benchmark_json=str(tmp_path / "storage.json"),
        )


def test_benchmark_plan_requires_release_evidence_before_release_bundle(tmp_path):
    with pytest.raises(ValueError, match="release_bundle requires release_evidence"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            release_bundle=ReleaseBundlePlanConfig(
                output_dir=str(tmp_path / "release-bundle"),
                output_json=str(tmp_path / "release-bundle-manifest.json"),
            ),
        )


def test_release_bundle_plan_rejects_non_boolean_strict_v1_flag(tmp_path):
    with pytest.raises(ValueError, match="release bundle require_complete_v1 must be boolean"):
        ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
            require_complete_v1=1,  # type: ignore[arg-type]
        )


def test_benchmark_plan_release_evidence_can_use_planned_engine_probe_outputs(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            storage_benchmark_json=str(tmp_path / "storage.json"),
        ),
        engine_probes=(
            EngineProbePlanConfig(
                backend="vllm",
                handoff_json=str(tmp_path / "vllm-handoff.json"),
                probe_factory="probe:factory",
                output_json=str(tmp_path / "vllm-probe.json"),
                actions_output_json=str(tmp_path / "vllm-actions.json"),
            ),
            EngineProbePlanConfig(
                backend="sglang",
                handoff_json=str(tmp_path / "sglang-handoff.json"),
                probe_factory="probe:factory",
                output_json=str(tmp_path / "sglang-probe.json"),
                actions_output_json=str(tmp_path / "sglang-actions.json"),
            ),
        ),
    )

    release_argv = build_v1_benchmark_plan(config).post_benchmark_commands[-1].argv

    assert str(tmp_path / "vllm-probe.json") in release_argv
    assert str(tmp_path / "sglang-probe.json") in release_argv
    assert str(tmp_path / "vllm-actions.json") in release_argv
    assert str(tmp_path / "sglang-actions.json") in release_argv


def test_benchmark_plan_requires_all_release_backends_when_using_planned_probe_outputs(tmp_path):
    with pytest.raises(ValueError, match="all release backends"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                storage_benchmark_json=str(tmp_path / "storage.json"),
            ),
            engine_probes=(
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "handoff.json"),
                    probe_factory="probe:factory",
                    output_json=str(tmp_path / "probe.json"),
                    actions_output_json=str(tmp_path / "actions.json"),
                ),
            ),
        )


def test_benchmark_plan_rejects_generated_artifact_output_path_collisions(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("memory", "disk", "unity_catalog"),
                uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            ),
            engine_probes=(
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "vllm-handoff.json"),
                    probe_factory="probe:factory",
                    output_json=str(tmp_path / "release-evidence.json"),
                ),
                EngineProbePlanConfig(
                    backend="sglang",
                    handoff_json=str(tmp_path / "sglang-handoff.json"),
                    probe_factory="probe:factory",
                    output_json=str(tmp_path / "sglang-probe.json"),
                ),
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
            ),
        )


def test_benchmark_plan_rejects_release_bundle_output_path_collisions(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("memory", "disk", "unity_catalog"),
                uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
            ),
            release_bundle=ReleaseBundlePlanConfig(
                output_dir=str(tmp_path / "release-bundle"),
                output_json=str(tmp_path / "release-evidence.json"),
            ),
        )


def test_benchmark_plan_rejects_release_bundle_output_dir_colliding_with_generated_file(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("memory", "disk", "unity_catalog"),
                uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
            ),
            release_bundle=ReleaseBundlePlanConfig(
                output_dir=str(tmp_path / "release-evidence.json"),
                output_json=str(tmp_path / "release-bundle-manifest.json"),
            ),
        )


def test_benchmark_plan_rejects_native_probe_factories_output_path_collisions(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
            ),
            native_probe_factories_output_json=str(tmp_path / "storage.json"),
        )


def test_benchmark_plan_rejects_engine_probe_native_factories_output_path_collisions(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            engine_probes=(
                EngineProbePlanConfig(
                    backend="vllm",
                    handoff_json=str(tmp_path / "vllm-handoff.json"),
                    probe_factory="vllm_probe:factory",
                    output_json=str(tmp_path / "vllm-probe.json"),
                    native_probe_factories_output_json=str(tmp_path / "vllm-probe.json"),
                ),
            ),
        )


def test_build_v1_benchmark_plan_can_generate_and_bundle_release_preflight(tmp_path):
    release_preflight_json = str(tmp_path / "release-inputs.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
        ),
        release_preflight_output_json=release_preflight_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    preflight_command = next(command for command in plan.commands if command.name == "preflight-release-evidence")
    bundle_command = plan.post_benchmark_commands[-1]

    assert [command.name for command in plan.commands][-5:] == [
        "run-benchmark",
        "run-storage-benchmark",
        "preflight-release-evidence",
        "validate-release-evidence",
        "build-release-bundle",
    ]
    assert record["release_preflight_output_json"] == release_preflight_json
    assert record["release_bundle"]["preflight_json"] == release_preflight_json
    assert preflight_command.argv[:3] == ("python", "-m", "document_kv_cache.release_evidence")
    assert "--preflight-only" in preflight_command.argv
    assert preflight_command.argv[preflight_command.argv.index("--preflight-output-json") + 1] == (
        release_preflight_json
    )
    assert "--output-json" not in preflight_command.argv
    assert preflight_command.argv.count("--engine-probe-json") == 2
    assert preflight_command.argv.count("--engine-actions-json") == 2
    assert bundle_command.argv.count("--preflight-json") == 1
    assert bundle_command.argv[bundle_command.argv.index("--preflight-json") + 1] == release_preflight_json


def test_build_v1_benchmark_plan_allows_equivalent_generated_release_preflight_bundle_path(tmp_path):
    release_preflight_json = str(tmp_path / "release-inputs.json")
    equivalent_release_preflight_json = str(tmp_path / "subdir" / ".." / "release-inputs.json")
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("memory", "disk", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
        release_bundle=ReleaseBundlePlanConfig(
            output_dir=str(tmp_path / "release-bundle"),
            output_json=str(tmp_path / "release-bundle-manifest.json"),
            preflight_json=equivalent_release_preflight_json,
        ),
        release_preflight_output_json=release_preflight_json,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    bundle_command = plan.post_benchmark_commands[-1]

    assert record["release_bundle"]["preflight_json"] == release_preflight_json
    assert bundle_command.argv.count("--preflight-json") == 1
    assert bundle_command.argv[bundle_command.argv.index("--preflight-json") + 1] == release_preflight_json


def test_benchmark_plan_rejects_conflicting_generated_release_preflight_bundle_path(tmp_path):
    with pytest.raises(
        ValueError,
        match="release bundle preflight_json must match release_preflight_output_json",
    ):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("memory", "disk", "unity_catalog"),
                uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
            ),
            release_bundle=ReleaseBundlePlanConfig(
                output_dir=str(tmp_path / "release-bundle"),
                output_json=str(tmp_path / "release-bundle-manifest.json"),
                preflight_json=str(tmp_path / "other-release-inputs.json"),
            ),
            release_preflight_output_json=str(tmp_path / "release-inputs.json"),
        )


def test_benchmark_plan_release_preflight_requires_release_evidence(tmp_path):
    with pytest.raises(ValueError, match="release_preflight_output_json requires release_evidence"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            release_preflight_output_json=str(tmp_path / "release-inputs.json"),
        )


def test_benchmark_plan_rejects_release_preflight_output_path_collisions(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
            ),
            release_preflight_output_json=str(tmp_path / "storage.json"),
        )


def test_benchmark_plan_rejects_repository_hygiene_output_path_collisions(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
            ),
            repository_hygiene_output_json=str(tmp_path / "storage.json"),
        )


def test_benchmark_plan_rejects_github_governance_output_path_collisions(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
            ),
            github_governance_output_json=str(tmp_path / "storage.json"),
        )


def test_benchmark_plan_rejects_equivalent_generated_artifact_output_paths(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "subdir" / ".." / "results.json"),
            ),
        )


def test_benchmark_plan_rejects_local_uri_alias_generated_artifact_output_paths(tmp_path):
    with pytest.raises(ValueError, match="output paths must be distinct"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=f"disk:{tmp_path / 'results.json'}",
            ),
        )


def test_engine_probe_plan_rejects_empty_metadata_keys(tmp_path):
    with pytest.raises(ValueError, match="metadata entries"):
        EngineProbePlanConfig(
            backend="vllm",
            handoff_json=str(tmp_path / "handoff.json"),
            probe_factory="probe:factory",
            output_json=str(tmp_path / "probe.json"),
            metadata=("=value",),
        )


def test_benchmark_plan_requires_release_storage_readers_for_planned_release_evidence(tmp_path):
    with pytest.raises(ValueError, match="release readers"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            storage_benchmark=StorageBenchmarkPlanConfig(
                workspace_dir="/local_disk0/cachet-storage-benchmark",
                output_json=str(tmp_path / "storage.json"),
                readers=("disk",),
            ),
            release_evidence=ReleaseEvidencePlanConfig(
                output_json=str(tmp_path / "release-evidence.json"),
                engine_probe_jsons=(
                    str(tmp_path / "vllm-probe.json"),
                    str(tmp_path / "sglang-probe.json"),
                ),
                engine_actions_jsons=release_action_jsons(tmp_path),
            ),
        )


def test_benchmark_plan_accepts_release_storage_readers_in_any_order(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
            readers=("disk", "memory", "unity_catalog"),
            uc_volume_root="/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ),
        release_evidence=ReleaseEvidencePlanConfig(
            output_json=str(tmp_path / "release-evidence.json"),
            engine_probe_jsons=(
                str(tmp_path / "vllm-probe.json"),
                str(tmp_path / "sglang-probe.json"),
            ),
            engine_actions_jsons=release_action_jsons(tmp_path),
        ),
    )

    plan = build_v1_benchmark_plan(config)

    assert plan.post_benchmark_commands[-1].name == "validate-release-evidence"


def test_storage_benchmark_plan_config_validates_reader_selection(tmp_path):
    with pytest.raises(ValueError, match="Unsupported"):
        StorageBenchmarkPlanConfig(
            workspace_dir=str(tmp_path / "workspace"),
            output_json=str(tmp_path / "storage.json"),
            readers=("object-store",),
        )

    with pytest.raises(ValueError, match="uc_volume_root"):
        StorageBenchmarkPlanConfig(
            workspace_dir=str(tmp_path / "workspace"),
            output_json=str(tmp_path / "storage.json"),
            readers=("unity_catalog",),
        )

    with pytest.raises(ValueError, match="uc_volume_root"):
        StorageBenchmarkPlanConfig(
            workspace_dir=str(tmp_path / "workspace"),
            output_json=str(tmp_path / "storage.json"),
            readers=("unity_catalog",),
            uc_volume_root="",
        )


def test_storage_benchmark_plan_defaults_to_memory_and_disk_without_uc_root(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        storage_benchmark=StorageBenchmarkPlanConfig(
            workspace_dir="/local_disk0/cachet-storage-benchmark",
            output_json=str(tmp_path / "storage.json"),
        ),
    )

    storage_argv = build_v1_benchmark_plan(config).post_benchmark_commands[0].argv

    assert storage_argv.count("--reader") == 2
    assert "memory" in storage_argv
    assert "disk" in storage_argv
    assert "unity_catalog" not in storage_argv


def test_benchmark_plan_requires_all_v1_datasets_by_default(tmp_path):
    with pytest.raises(ValueError, match="missing required V1 datasets"):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=(
                BenchmarkDatasetPath(
                    dataset="biography",
                    raw_jsonl=str(tmp_path / "raw.jsonl"),
                    prepared_jsonl=str(tmp_path / "prepared.jsonl"),
                ),
            ),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
        )


def test_benchmark_plan_allows_partial_smoke_when_requested(tmp_path):
    config = BenchmarkPlanConfig(
        suite_id="smoke",
        dataset_paths=(
            BenchmarkDatasetPath(
                dataset="biography",
                raw_jsonl=str(tmp_path / "raw.jsonl"),
                prepared_jsonl=str(tmp_path / "prepared.jsonl"),
            ),
        ),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        require_all_v1_datasets=False,
    )

    plan = build_v1_benchmark_plan(config)

    assert len(plan.preparation_commands) == 1
    assert "biography=" + str(tmp_path / "prepared.jsonl") in plan.benchmark_command.argv


def test_write_benchmark_job_plan_shell_emits_executable_script(tmp_path):
    plan = build_v1_benchmark_plan(
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
        )
    )
    path = tmp_path / "run.sh"

    write_benchmark_job_plan_shell(plan, path)

    content = path.read_text(encoding="utf-8")
    assert content.startswith("#!/usr/bin/env bash\nset -euo pipefail")
    assert "document_kv_cache.dataset_prep" in content
    assert "document_kv_cache.benchmark_runner" in content
    assert path.stat().st_mode & 0o111


def test_main_prints_plan_json_for_full_dataset_set(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--raw-dataset",
            f"hotpotqa={tmp_path / 'raw' / 'hotpotqa.jsonl'}",
            "--raw-dataset",
            f"musique={tmp_path / 'raw' / 'musique.jsonl'}",
            "--raw-dataset",
            f"niah={tmp_path / 'raw' / 'niah.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--benchmark-output-json",
            str(tmp_path / "results.json"),
        ]
    )

    assert exit_code == 0
    record = json.loads(capsys.readouterr().out)
    assert record["suite_id"] == "v1-openai-compatible"
    assert len(record["datasets"]) == 4
    assert record["commands"][0]["argv"][0] == sys.executable
    assert record["commands"][-1]["name"] == "run-benchmark"


def test_main_round_trips_complete_runtime_provenance(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--canonical-model-id",
            "Qwen/Qwen3-4B-Instruct-2507",
            "--lora-id",
            "base",
            "--serving-platform",
            "vllm",
            "--model-dtype",
            "bfloat16",
            "--model-quantization",
            "none",
            "--runtime-kv-dtype",
            "bfloat16",
            "--layout-version",
            "qwen3-v1",
            "--payload-axis-order",
            "layer_kv_head_token_dim",
            "--block-size",
            "16",
            "--key-position-encoding",
            "pre_rope",
            "--rope-theta",
            "1000000",
            "--rope-rotary-dim",
            "128",
            "--tensor-parallel-size",
            "1",
            "--pipeline-parallel-size",
            "1",
        ]
    )

    assert exit_code == 0
    record = json.loads(capsys.readouterr().out)
    command = next(
        command for command in record["commands"] if command["name"] == "run-benchmark"
    )
    expected = {
        "canonical_model_id": "Qwen/Qwen3-4B-Instruct-2507",
        "lora_id": "base",
        "serving_platform": "vllm",
        "model_dtype": "bfloat16",
        "model_quantization": "none",
        "runtime_kv_dtype": "bfloat16",
        "layout_version": "qwen3-v1",
        "payload_axis_order": "layer_kv_head_token_dim",
        "block_size": 16,
        "key_position_encoding": "pre_rope",
        "rope_theta": 1_000_000.0,
        "rope_rotary_dim": 128,
        "tensor_parallel_size": 1,
        "pipeline_parallel_size": 1,
    }
    assert {key: record["experiment"][key] for key in expected} == expected
    for field_name, expected_value in expected.items():
        flag = "--" + field_name.replace("_", "-")
        assert _parameter_values(command["argv"], flag) == [str(expected_value)]


def test_main_writes_json_and_shell_outputs(tmp_path):
    plan_json = tmp_path / "plan.json"
    plan_sh = tmp_path / "plan.sh"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--plan-output-json",
            str(plan_json),
            "--plan-output-sh",
            str(plan_sh),
        ]
    )

    assert exit_code == 0
    assert json.loads(plan_json.read_text(encoding="utf-8"))["datasets"][0]["dataset"] == "biography"
    assert "document_kv_cache.benchmark_runner" in plan_sh.read_text(encoding="utf-8")


def test_main_can_plan_benchmark_handoff_enrichment(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-manifest-json",
            f"biography={tmp_path / 'handoffs' / 'biography-manifest.json'}",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    command_names = [command["name"] for command in record["commands"]]
    enrich_argv = record["commands"][command_names.index("enrich-biography-handoffs")]["argv"]
    benchmark_argv = record["commands"][command_names.index("run-benchmark")]["argv"]
    expected_handoff_jsonl = tmp_path / "prepared" / "biography.handoffs.jsonl"

    assert exit_code == 0
    assert command_names == ["prepare-biography", "enrich-biography-handoffs", "run-benchmark"]
    assert enrich_argv[enrich_argv.index("--manifest-json") + 1] == str(
        tmp_path / "handoffs" / "biography-manifest.json"
    )
    assert enrich_argv[enrich_argv.index("--output-jsonl") + 1] == str(expected_handoff_jsonl)
    assert f"biography={expected_handoff_jsonl}" in benchmark_argv
    assert record["datasets"][0]["handoff_jsonl"] == str(expected_handoff_jsonl)
    assert record["datasets"][0]["benchmark_jsonl"] == str(expected_handoff_jsonl)


def test_main_can_plan_generated_benchmark_handoff_bundles(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-generator-factory",
            "my_runtime.kv_generator:create_generator",
            "--benchmark-handoff-output-dir",
            str(tmp_path / "cachet-handoffs"),
            "--benchmark-handoff-dtype",
            "bfloat16",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    command_names = [command["name"] for command in record["commands"]]
    bundle_argv = record["commands"][command_names.index("generate-biography-handoff-bundles")]["argv"]
    enrich_argv = record["commands"][command_names.index("enrich-biography-handoffs")]["argv"]
    expected_manifest_json = tmp_path / "cachet-handoffs" / "biography-manifest.json"
    expected_handoff_jsonl = tmp_path / "prepared" / "biography.handoffs.jsonl"

    assert exit_code == 0
    assert command_names == [
        "prepare-biography",
        "generate-biography-handoff-bundles",
        "enrich-biography-handoffs",
        "run-benchmark",
    ]
    assert bundle_argv[bundle_argv.index("--output-dir") + 1] == str(tmp_path / "cachet-handoffs")
    assert bundle_argv[bundle_argv.index("--shard-uri") + 1] == str(
        tmp_path / "cachet-handoffs" / "biography" / "cachet-benchmark.kvpack"
    )
    assert bundle_argv[bundle_argv.index("--output-manifest-json") + 1] == str(expected_manifest_json)
    assert bundle_argv[bundle_argv.index("--generator-factory") + 1] == "my_runtime.kv_generator:create_generator"
    assert bundle_argv[bundle_argv.index("--dtype") + 1] == "bfloat16"
    assert enrich_argv[enrich_argv.index("--manifest-json") + 1] == str(expected_manifest_json)
    assert record["benchmark_handoff_generator_factory"] == "my_runtime.kv_generator:create_generator"
    assert record["benchmark_handoff_output_dir"] == str(tmp_path / "cachet-handoffs")
    assert record["benchmark_handoff_dtype"] == "bfloat16"
    assert record["benchmark_handoff_backend"] == "vllm"
    assert record["datasets"][0]["handoff_manifest_json"] == str(expected_manifest_json)
    assert record["datasets"][0]["handoff_jsonl"] == str(expected_handoff_jsonl)


def test_main_can_plan_sglang_generated_benchmark_handoff_page_keys(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-generator-factory",
            "my_runtime.kv_generator:create_generator",
            "--benchmark-handoff-backend",
            "sglang",
            "--benchmark-handoff-sglang-hicache-page-size",
            "16",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    command_names = [command["name"] for command in record["commands"]]
    bundle_argv = record["commands"][command_names.index("generate-biography-handoff-bundles")]["argv"]

    assert exit_code == 0
    assert bundle_argv[bundle_argv.index("--backend") + 1] == "sglang"
    assert bundle_argv[bundle_argv.index("--sglang-hicache-page-size") + 1] == "16"
    assert record["benchmark_handoff_backend"] == "sglang"
    assert record["benchmark_handoff_sglang_hicache_page_size"] == 16


def test_main_can_plan_chunk_checksums_and_cold_load_sidecars(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-generator-factory",
            "my_runtime.kv_generator:create_generator",
            "--benchmark-handoff-output-dir",
            str(tmp_path / "cachet-handoffs"),
            "--benchmark-handoff-payload-chunk-checksums",
            "--benchmark-handoff-cold-load-sidecars",
            "layer_major",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    commands = {command["name"]: command["argv"] for command in record["commands"]}

    assert exit_code == 0
    assert list(commands) == [
        "prepare-biography",
        "generate-biography-handoff-bundles",
        "build-biography-cold-load-sidecars",
        "enrich-biography-handoffs",
        "run-benchmark",
    ]
    assert "--payload-chunk-checksums" in commands["generate-biography-handoff-bundles"]
    assert commands["build-biography-cold-load-sidecars"] == [
        sys.executable,
        "-m",
        "vllm_kv_injection.cold_load",
        "--manifest",
        str(tmp_path / "cachet-handoffs" / "biography-manifest.json"),
        "--workers",
        "8",
        "--summary-json",
        str(tmp_path / "cachet-handoffs" / "biography-cold-load-sidecars.json"),
    ]
    assert record["benchmark_handoff_payload_chunk_checksums"] is True
    assert record["benchmark_handoff_cold_load_sidecars"] == "layer_major"


@pytest.mark.parametrize("sidecars", (None, "chunk_digests", "layer_major"))
def test_plan_builds_cold_load_sidecars_between_generation_and_enrichment(tmp_path, sidecars):
    from document_kv_cache.benchmark_plan_executor import execute_benchmark_job_plan

    handoff_dir = tmp_path / "handoff-bundles"
    config = BenchmarkPlanConfig(
        suite_id="v1-g6-l4",
        dataset_paths=_v1_handoff_dataset_paths(tmp_path),
        base_url="http://localhost:8000",
        benchmark_output_json=str(tmp_path / "results.json"),
        benchmark_handoff_generator_factory="my_runtime.kv_generator:create_generator",
        benchmark_handoff_output_dir=str(handoff_dir),
        benchmark_handoff_payload_chunk_checksums=True,
        benchmark_handoff_cold_load_sidecars=sidecars,
    )

    plan = build_v1_benchmark_plan(config)
    record = benchmark_job_plan_to_record(plan)
    names = [command.name for command in plan.commands]
    argv = {command.name: command.argv for command in plan.commands}

    assert record["benchmark_handoff_payload_chunk_checksums"] is True
    assert record["benchmark_handoff_cold_load_sidecars"] == sidecars
    for dataset in SUPPORTED_V1_DATASETS:
        generate = names.index(f"generate-{dataset}-handoff-bundles")
        assert "--payload-chunk-checksums" in argv[names[generate]]
        if sidecars is None:
            assert names[generate + 1] == f"enrich-{dataset}-handoffs"
            continue
        assert names[generate + 1 : generate + 3] == [
            f"build-{dataset}-cold-load-sidecars",
            f"enrich-{dataset}-handoffs",
        ]
        assert argv[f"build-{dataset}-cold-load-sidecars"] == (
            "python",
            "-m",
            "vllm_kv_injection.cold_load",
            "--manifest",
            str(handoff_dir / f"{dataset}-manifest.json"),
            "--workers",
            "8",
            "--summary-json",
            str(handoff_dir / f"{dataset}-cold-load-sidecars.json"),
            *(("--no-layer-major",) if sidecars == "chunk_digests" else ()),
        )
    assert all(result.ok for result in execute_benchmark_job_plan(record, dry_run=True))


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"benchmark_handoff_payload_chunk_checksums": 1}, "payload_chunk_checksums must be a boolean"),
        ({"benchmark_handoff_payload_chunk_digest": "md5"}, "chunk digest must be one of sha256, blake3"),
        ({"benchmark_handoff_cold_load_sidecars": "shadow"}, "must be one of chunk_digests, layer_major"),
        (
            {"benchmark_handoff_payload_chunk_checksums": False},
            "cold_load_sidecars requires benchmark_handoff_payload_chunk_checksums",
        ),
        ({"benchmark_handoff_backend": "sglang"}, "payload_chunk_checksums requires benchmark_handoff_backend='vllm'"),
        (
            {
                "benchmark_handoff_generator_factory": None,
                "benchmark_handoff_output_dir": None,
                "benchmark_handoff_cold_load_sidecars": None,
            },
            "generator options require benchmark_handoff_generator_factory",
        ),
    ),
)
def test_plan_validates_chunk_checksum_and_cold_load_sidecar_options(tmp_path, overrides, message):
    options = {
        "benchmark_handoff_generator_factory": "my_runtime.kv_generator:create_generator",
        "benchmark_handoff_output_dir": str(tmp_path / "handoff-bundles"),
        "benchmark_handoff_payload_chunk_checksums": True,
        "benchmark_handoff_cold_load_sidecars": "layer_major",
        **overrides,
    }

    with pytest.raises(ValueError, match=message):
        BenchmarkPlanConfig(
            suite_id="v1-g6-l4",
            dataset_paths=_v1_handoff_dataset_paths(tmp_path),
            base_url="http://localhost:8000",
            benchmark_output_json=str(tmp_path / "results.json"),
            **options,
        )


def test_main_can_use_explicit_benchmark_handoff_output_jsonl(tmp_path):
    plan_json = tmp_path / "plan.json"
    handoff_jsonl = tmp_path / "benchmarks" / "biography.enriched.jsonl"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-manifest",
            f"biography={tmp_path / 'handoffs' / 'biography-manifest.json'}",
            "--benchmark-handoff-output-jsonl",
            f"biography={handoff_jsonl}",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    benchmark_argv = record["commands"][-1]["argv"]

    assert exit_code == 0
    assert record["datasets"][0]["handoff_jsonl"] == str(handoff_jsonl)
    assert f"biography={handoff_jsonl}" in benchmark_argv


def test_main_can_include_storage_benchmark_command(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-reader",
            "disk",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert record["commands"][-1]["name"] == "run-storage-benchmark"
    assert record["storage_benchmark_output_json"] == str(tmp_path / "storage.json")
    assert record["commands"][-1]["argv"].count("--reader") == 1
    assert "disk" in record["commands"][-1]["argv"]


def test_main_can_include_release_evidence_validation_command(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--evidence-policy",
            "publication",
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "sglang-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "vllm-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "sglang-actions.json"),
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    release_argv = record["commands"][-1]["argv"]

    assert exit_code == 0
    assert record["commands"][-1]["name"] == "validate-release-evidence"
    assert record["release_evidence_output_json"] == str(tmp_path / "release-evidence.json")
    assert record["release_storage_benchmark_json"] == str(tmp_path / "storage.json")
    assert record["release_engine_probe_jsons"] == [
        str(tmp_path / "vllm-probe.json"),
        str(tmp_path / "sglang-probe.json"),
    ]
    assert record["release_engine_actions_jsons"] == [
        str(tmp_path / "vllm-actions.json"),
        str(tmp_path / "sglang-actions.json"),
    ]
    assert release_argv[release_argv.index("--storage-benchmark-json") + 1] == str(tmp_path / "storage.json")
    assert release_argv.count("--engine-probe-json") == 2
    assert release_argv.count("--engine-actions-json") == 2


def test_main_can_include_planned_engine_probes_and_release_evidence_validation(tmp_path):
    plan_json = tmp_path / "plan.json"
    targets_json = tmp_path / "engine-probe-targets.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--engine-probe-handoff-json",
            f"vllm={tmp_path / 'vllm-handoff.json'}",
            "--engine-probe-factory",
            "vllm=vllm_probe:factory",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'vllm-probe.json'}",
            "--engine-probe-actions-output-json",
            f"vllm={tmp_path / 'vllm-actions.json'}",
            "--engine-probe-native-probe-factories-output-json",
            f"vllm={tmp_path / 'vllm-native-probe-factories.json'}",
            "--engine-probe-native-delegate-factory",
            "vllm=document_kv_vllm_native_adapter:build_probe",
            "--engine-probe-payload-uri",
            f"vllm=disk:{tmp_path / 'vllm.kv'}",
            "--engine-probe-metadata",
            "vllm=probe.source=cli",
            "--engine-probe-vllm-runtime-preflight-output-json",
            f"vllm={tmp_path / 'vllm-runtime-preflight.json'}",
            "--engine-probe-vllm-runtime-preflight-layer-names-json",
            f"vllm={tmp_path / 'vllm-layer-names.json'}",
            "--engine-probe-handoff-json",
            f"sglang={tmp_path / 'sglang-handoff.json'}",
            "--engine-probe-factory",
            "sglang=sglang_probe:factory",
            "--engine-probe-output-json",
            f"sglang={tmp_path / 'sglang-probe.json'}",
            "--engine-probe-actions-output-json",
            f"sglang={tmp_path / 'sglang-actions.json'}",
            "--engine-probe-native-probe-factories-output-json",
            f"sglang={tmp_path / 'sglang-native-probe-factories.json'}",
            "--engine-probe-sglang-runtime-preflight-output-json",
            f"sglang={tmp_path / 'sglang-runtime-preflight.json'}",
            "--engine-probe-sglang-runtime-preflight-launch-config-json",
            f"sglang={tmp_path / 'sglang-launch-config.json'}",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--evidence-policy",
            "publication",
            "--plan-output-json",
            str(plan_json),
            "--engine-probe-targets-output-json",
            str(targets_json),
            "--engine-probe-targets-release-safe",
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    targets_record = json.loads(targets_json.read_text(encoding="utf-8"))
    command_names = [command["name"] for command in record["commands"]]
    vllm_argv = record["commands"][command_names.index("run-vllm-engine-probe")]["argv"]
    release_argv = record["commands"][-1]["argv"]

    assert exit_code == 0
    assert command_names[-4:] == [
        "run-storage-benchmark",
        "run-sglang-engine-probe",
        "run-vllm-engine-probe",
        "validate-release-evidence",
    ]
    assert record["release_engine_probe_jsons"] == [
        str(tmp_path / "sglang-probe.json"),
        str(tmp_path / "vllm-probe.json"),
    ]
    assert record["release_engine_actions_jsons"] == [
        str(tmp_path / "sglang-actions.json"),
        str(tmp_path / "vllm-actions.json"),
    ]
    assert record["planned_engine_probes"][0]["backend"] == "sglang"
    assert record["planned_engine_probes"][0]["actions_output_json"] == str(tmp_path / "sglang-actions.json")
    assert record["planned_engine_probes"][0]["sglang_runtime_preflight_output_json"] == (
        str(tmp_path / "sglang-runtime-preflight.json")
    )
    assert record["planned_engine_probes"][0]["sglang_runtime_preflight_launch_config_json"] == (
        str(tmp_path / "sglang-launch-config.json")
    )
    assert record["planned_engine_probes"][0]["native_probe_factories_output_json"] == (
        str(tmp_path / "sglang-native-probe-factories.json")
    )
    assert record["planned_engine_probes"][1]["metadata"] == ["probe.source=cli"]
    assert record["planned_engine_probes"][1]["native_probe_delegate_factory"] == (
        "document_kv_vllm_native_adapter:build_probe"
    )
    assert record["planned_engine_probes"][1]["vllm_runtime_preflight_output_json"] == (
        str(tmp_path / "vllm-runtime-preflight.json")
    )
    assert record["planned_engine_probes"][1]["vllm_runtime_preflight_layer_names_json"] == (
        str(tmp_path / "vllm-layer-names.json")
    )
    assert record["planned_engine_probes"][1]["native_probe_factories_output_json"] == (
        str(tmp_path / "vllm-native-probe-factories.json")
    )
    assert vllm_argv[vllm_argv.index("--expected-backend") + 1] == "vllm"
    assert vllm_argv[vllm_argv.index("--payload-uri") + 1] == f"disk:{tmp_path / 'vllm.kv'}"
    assert vllm_argv[vllm_argv.index("--actions-output-json") + 1] == str(tmp_path / "vllm-actions.json")
    assert release_argv.count("--engine-probe-json") == 2
    assert release_argv.count("--engine-actions-json") == 2
    assert str(tmp_path / "vllm-probe.json") in release_argv
    assert str(tmp_path / "sglang-probe.json") in release_argv
    assert str(tmp_path / "vllm-actions.json") in release_argv
    assert str(tmp_path / "sglang-actions.json") in release_argv
    assert targets_record["record_type"] == ENGINE_PROBE_TARGETS_RECORD_TYPE
    assert targets_record["release_safe"] is True
    assert [probe["backend"] for probe in targets_record["probes"]] == ["sglang", "vllm"]
    assert [probe["actions_output_json"] for probe in targets_record["probes"]] == [
        str(tmp_path / "sglang-actions.json"),
        str(tmp_path / "vllm-actions.json"),
    ]
    assert targets_record["probes"][1]["metadata"] == ["probe.source=cli"]
    assert targets_record["probes"][1]["native_probe_delegate_factory"] == (
        "document_kv_vllm_native_adapter:build_probe"
    )
    assert targets_record["probes"][1]["vllm_runtime_preflight_output_json"] == (
        str(tmp_path / "vllm-runtime-preflight.json")
    )
    assert targets_record["probes"][1]["vllm_runtime_preflight_layer_names_json"] == (
        str(tmp_path / "vllm-layer-names.json")
    )
    assert targets_record["probes"][1]["native_probe_factories_output_json"] == (
        str(tmp_path / "vllm-native-probe-factories.json")
    )
    assert targets_record["probes"][0]["sglang_runtime_preflight_output_json"] == (
        str(tmp_path / "sglang-runtime-preflight.json")
    )
    assert targets_record["probes"][0]["sglang_runtime_preflight_launch_config_json"] == (
        str(tmp_path / "sglang-launch-config.json")
    )
    assert targets_record["probes"][0]["native_probe_factories_output_json"] == (
        str(tmp_path / "sglang-native-probe-factories.json")
    )
    databricks_targets = read_databricks_engine_probe_targets_json(targets_json)
    assert databricks_targets[0].sglang_runtime_preflight_output_json == str(
        tmp_path / "sglang-runtime-preflight.json"
    )
    assert databricks_targets[0].sglang_runtime_preflight_launch_config_json == str(
        tmp_path / "sglang-launch-config.json"
    )
    assert databricks_targets[0].native_probe_factories_output_json == str(
        tmp_path / "sglang-native-probe-factories.json"
    )
    assert databricks_targets[1].metadata == ("probe.source=cli",)
    assert databricks_targets[1].native_probe_delegate_factory == "document_kv_vllm_native_adapter:build_probe"
    assert databricks_targets[1].vllm_runtime_preflight_output_json == str(
        tmp_path / "vllm-runtime-preflight.json"
    )
    assert databricks_targets[1].vllm_runtime_preflight_layer_names_json == str(
        tmp_path / "vllm-layer-names.json"
    )
    assert databricks_targets[1].native_probe_factories_output_json == str(
        tmp_path / "vllm-native-probe-factories.json"
    )


def test_main_can_derive_planned_engine_probe_handoff_from_fixture_output_dir(tmp_path):
    plan_json = tmp_path / "plan.json"
    targets_json = tmp_path / "targets.json"
    fixture_dir = tmp_path / "vllm-fixture"
    expected_handoff_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]
    expected_layer_names_json = fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["vllm_layer_names"]

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-fixture-output-dir",
            f"vllm={fixture_dir}",
            "--engine-probe-fixture-payload-mode",
            "vllm=merged",
            "--engine-probe-factory",
            "vllm=vllm_probe:factory",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'vllm-probe.json'}",
            "--engine-probe-vllm-runtime-preflight-output-json",
            f"vllm={fixture_dir / 'vllm-runtime-preflight.json'}",
            "--engine-probe-actions-output-json",
            f"vllm={tmp_path / 'vllm-actions.json'}",
            "--plan-output-json",
            str(plan_json),
            "--engine-probe-targets-output-json",
            str(targets_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    targets_record = json.loads(targets_json.read_text(encoding="utf-8"))
    command_names = [command["name"] for command in record["commands"]]
    fixture_argv = record["commands"][command_names.index("write-vllm-engine-probe-fixture")]["argv"]
    probe_argv = record["commands"][command_names.index("run-vllm-engine-probe")]["argv"]

    assert exit_code == 0
    assert command_names[-2:] == [
        "write-vllm-engine-probe-fixture",
        "run-vllm-engine-probe",
    ]
    assert fixture_argv[fixture_argv.index("--output-dir") + 1] == str(fixture_dir)
    assert fixture_argv[fixture_argv.index("--payload-mode") + 1] == "merged"
    assert probe_argv[probe_argv.index("--handoff-json") + 1] == str(expected_handoff_json)
    assert record["planned_engine_probes"][0]["handoff_json"] == str(expected_handoff_json)
    assert record["planned_engine_probes"][0]["fixture_output_dir"] == str(fixture_dir)
    assert record["planned_engine_probes"][0]["fixture_payload_mode"] == "merged"
    assert record["planned_engine_probes"][0]["vllm_runtime_preflight_layer_names_json"] == str(
        expected_layer_names_json
    )
    assert targets_record["probes"][0]["vllm_runtime_preflight_layer_names_json"] == str(
        expected_layer_names_json
    )
    assert record["release_engine_probe_jsons"] == []
    assert record["release_engine_actions_jsons"] == []


def test_main_derives_fixture_actions_for_release_planned_engine_probes(tmp_path):
    plan_json = tmp_path / "plan.json"
    vllm_fixture_dir = tmp_path / "vllm-fixture"
    sglang_fixture_dir = tmp_path / "sglang-fixture"
    vllm_actions_json = vllm_fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["actions"]
    sglang_actions_json = sglang_fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["actions"]

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--engine-probe-fixture-output-dir",
            f"vllm={vllm_fixture_dir}",
            "--engine-probe-fixture-output-dir",
            f"sglang={sglang_fixture_dir}",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'vllm-probe.json'}",
            "--engine-probe-output-json",
            f"sglang={tmp_path / 'sglang-probe.json'}",
            "--engine-probe-use-builtin-factories",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--evidence-policy",
            "publication",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    command_names = [command["name"] for command in record["commands"]]
    sglang_fixture_argv = record["commands"][command_names.index("write-sglang-engine-probe-fixture")]["argv"]
    vllm_fixture_argv = record["commands"][command_names.index("write-vllm-engine-probe-fixture")]["argv"]
    sglang_probe_argv = record["commands"][command_names.index("run-sglang-engine-probe")]["argv"]
    vllm_probe_argv = record["commands"][command_names.index("run-vllm-engine-probe")]["argv"]
    release_argv = record["commands"][-1]["argv"]
    planned_modes = {
        probe["backend"]: probe["fixture_payload_mode"]
        for probe in record["planned_engine_probes"]
    }

    assert exit_code == 0
    assert planned_modes == {"sglang": "merged", "vllm": "merged"}
    assert sglang_fixture_argv[sglang_fixture_argv.index("--payload-mode") + 1] == "merged"
    assert vllm_fixture_argv[vllm_fixture_argv.index("--payload-mode") + 1] == "merged"
    assert record["release_engine_actions_jsons"] == [str(sglang_actions_json), str(vllm_actions_json)]
    assert "--actions-output-json" not in sglang_probe_argv
    assert "--actions-output-json" not in vllm_probe_argv
    assert release_argv.count("--engine-actions-json") == 2
    assert str(sglang_actions_json) in release_argv
    assert str(vllm_actions_json) in release_argv


def test_main_can_fill_builtin_engine_probe_factories_for_planned_probes(tmp_path):
    plan_json = tmp_path / "plan.json"
    targets_json = tmp_path / "engine-probe-targets.json"
    vllm_fixture_dir = tmp_path / "vllm-fixture"
    sglang_fixture_dir = tmp_path / "sglang-fixture"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--engine-probe-fixture-output-dir",
            f"vllm={vllm_fixture_dir}",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'vllm-probe.json'}",
            "--engine-probe-actions-output-json",
            f"vllm={tmp_path / 'vllm-actions.json'}",
            "--engine-probe-native-probe-factories-output-json",
            f"vllm={tmp_path / 'vllm-native-probe-factories.json'}",
            "--engine-probe-fixture-output-dir",
            f"sglang={sglang_fixture_dir}",
            "--engine-probe-output-json",
            f"sglang={tmp_path / 'sglang-probe.json'}",
            "--engine-probe-actions-output-json",
            f"sglang={tmp_path / 'sglang-actions.json'}",
            "--engine-probe-native-probe-factories-output-json",
            f"sglang={tmp_path / 'sglang-native-probe-factories.json'}",
            "--engine-probe-sglang-runtime-preflight-output-json",
            f"sglang={tmp_path / 'sglang-runtime-preflight.json'}",
            "--engine-probe-sglang-runtime-preflight-launch-config-json",
            f"sglang={tmp_path / 'sglang-launch-config.json'}",
            "--engine-probe-use-builtin-factories",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--evidence-policy",
            "publication",
            "--plan-output-json",
            str(plan_json),
            "--engine-probe-targets-output-json",
            str(targets_json),
            "--engine-probe-targets-release-safe",
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    targets_record = json.loads(targets_json.read_text(encoding="utf-8"))
    factories = {probe["backend"]: probe["probe_factory"] for probe in record["planned_engine_probes"]}
    planned_modes = {
        probe["backend"]: probe["fixture_payload_mode"]
        for probe in record["planned_engine_probes"]
    }

    assert exit_code == 0
    assert factories == {
        "sglang": SGLANG_NATIVE_PROBE_FACTORY,
        "vllm": VLLM_NATIVE_PROBE_FACTORY,
    }
    assert planned_modes == {"sglang": "merged", "vllm": "merged"}
    assert targets_record["release_safe"] is True
    sglang_target = next(probe for probe in targets_record["probes"] if probe["backend"] == "sglang")
    vllm_target = next(probe for probe in targets_record["probes"] if probe["backend"] == "vllm")
    assert sglang_target["fixture_payload_mode"] == "merged"
    assert sglang_target["handoff_json"] == str(
        sglang_fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]
    )
    assert vllm_target["fixture_payload_mode"] == "merged"
    assert vllm_target["handoff_json"] == str(
        vllm_fixture_dir / DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES["handoff"]
    )
    assert sglang_target["sglang_runtime_preflight_output_json"] == str(
        tmp_path / "sglang-runtime-preflight.json"
    )
    assert sglang_target["sglang_runtime_preflight_launch_config_json"] == str(
        tmp_path / "sglang-launch-config.json"
    )
    assert sglang_target["native_probe_factories_output_json"] == str(
        tmp_path / "sglang-native-probe-factories.json"
    )
    assert vllm_target["native_probe_factories_output_json"] == str(
        tmp_path / "vllm-native-probe-factories.json"
    )
    assert {probe["probe_factory"] for probe in targets_record["probes"]} == {
        SGLANG_NATIVE_PROBE_FACTORY,
        VLLM_NATIVE_PROBE_FACTORY,
    }


def test_main_rejects_engine_probe_targets_output_without_planned_probes(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-targets-output-json",
            str(tmp_path / "engine-probe-targets.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "engine_probe_targets require planned engine_probes" in record["error"]


def test_main_rejects_engine_probe_targets_output_path_collision(capsys, tmp_path):
    target_json = tmp_path / "engine-probe-targets.json"
    exit_code = main(
        [
            *planned_release_probe_cli_args(tmp_path),
            "--plan-output-json",
            str(target_json),
            "--engine-probe-targets-output-json",
            str(target_json),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "output paths must be distinct" in record["error"]
    assert "engine_probe_targets_output_json" in record["error"]


def test_main_rejects_release_evidence_from_planned_engine_version_debug_probe(capsys, tmp_path):
    exit_code = main(
        [
            *planned_release_probe_cli_args(tmp_path),
            "--engine-probe-engine-version",
            "vllm=debug-vllm",
            "--plan-output-json",
            str(tmp_path / "plan.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "release_evidence cannot consume planned debug engine probes" in record["error"]
    assert "engine_version overrides" in record["error"]
    assert "vllm" in record["error"]


def test_main_rejects_release_evidence_from_planned_non_native_debug_probe(capsys, tmp_path):
    exit_code = main(
        [
            *planned_release_probe_cli_args(tmp_path),
            "--allow-non-native-engine-probe",
            "sglang",
            "--plan-output-json",
            str(tmp_path / "plan.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "release_evidence cannot consume planned debug engine probes" in record["error"]
    assert "non-native debug probes" in record["error"]
    assert "sglang" in record["error"]


def test_main_allows_debug_planned_engine_probes_when_release_uses_explicit_probe_jsons(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            *planned_release_probe_cli_args(tmp_path),
            "--engine-probe-engine-version",
            "vllm=debug-vllm",
            "--allow-non-native-engine-probe",
            "sglang",
            "--release-engine-probe-json",
            str(tmp_path / "native-vllm-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "native-sglang-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "native-vllm-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "native-sglang-actions.json"),
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    release_argv = record["commands"][-1]["argv"]

    assert exit_code == 0
    assert record["planned_engine_probes"][1]["engine_version"] == "debug-vllm"
    assert record["planned_engine_probes"][0]["allow_non_native_probe"] is True
    assert str(tmp_path / "native-vllm-probe.json") in release_argv
    assert str(tmp_path / "native-sglang-probe.json") in release_argv
    assert str(tmp_path / "native-vllm-actions.json") in release_argv
    assert str(tmp_path / "native-sglang-actions.json") in release_argv
    assert str(tmp_path / "vllm-probe.json") not in release_argv
    assert str(tmp_path / "sglang-probe.json") not in release_argv
    assert str(tmp_path / "vllm-actions.json") not in release_argv
    assert str(tmp_path / "sglang-actions.json") not in release_argv


def test_main_rejects_explicit_release_probe_json_aliasing_planned_debug_probe(capsys, tmp_path):
    exit_code = main(
        [
            *planned_release_probe_cli_args(tmp_path),
            "--engine-probe-engine-version",
            "vllm=debug-vllm",
            "--release-engine-probe-json",
            str(tmp_path / "native-sglang-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "native-vllm-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "native-sglang-actions.json"),
            "--plan-output-json",
            str(tmp_path / "plan.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "explicit engine_probe_jsons" in record["error"]
    assert "planned debug engine probe outputs" in record["error"]
    assert "vllm=" in record["error"]


def test_main_allows_explicit_release_probe_json_aliasing_planned_native_probe(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            *planned_release_probe_cli_args(tmp_path),
            "--release-engine-probe-json",
            str(tmp_path / "sglang-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "sglang-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "vllm-actions.json"),
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert record["release_engine_probe_jsons"] == [
        str(tmp_path / "sglang-probe.json"),
        str(tmp_path / "vllm-probe.json"),
    ]
    assert record["release_engine_actions_jsons"] == [
        str(tmp_path / "sglang-actions.json"),
        str(tmp_path / "vllm-actions.json"),
    ]


def test_main_can_include_release_bundle_command(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--evidence-policy",
            "publication",
            "--release-preflight-output-json",
            str(tmp_path / "release-inputs.json"),
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "sglang-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "vllm-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "sglang-actions.json"),
            "--release-bundle-output-dir",
            str(tmp_path / "release-bundle"),
            "--release-bundle-output-json",
            str(tmp_path / "release-bundle-manifest.json"),
            "--release-bundle-preflight-json",
            str(tmp_path / "release-inputs.json"),
            "--release-bundle-plan-execution-json",
            str(tmp_path / "plan-execution.json"),
            "--release-bundle-databricks-run-status-json",
            str(tmp_path / "databricks-run-status-benchmark.json"),
            "--release-bundle-databricks-run-status-json",
            str(tmp_path / "databricks-run-status-storage.json"),
            "--release-bundle-databricks-run-status-json",
            str(tmp_path / "databricks-run-status-engine-probe.json"),
            "--release-bundle-package-wheel",
            str(tmp_path / "dist" / "cachet_kv-0.3.1-py3-none-any.whl"),
            "--release-bundle-compatibility-benchmark-json",
            str(tmp_path / "g5-v1-benchmark.json"),
            "--release-bundle-compatibility-databricks-run-status-json",
            str(tmp_path / "g5-run-status.json"),
            "--release-bundle-sglang-live-v1-benchmark-json",
            str(tmp_path / "sglang-live-v1-benchmark.json"),
            "--release-bundle-pr-evidence-json",
            str(tmp_path / "pr-evidence.json"),
            "--release-bundle-requirements-matrix-md",
            str(tmp_path / "v1-requirements-matrix.md"),
            "--release-bundle-github-governance-json",
            str(tmp_path / "github-governance.json"),
            "--github-governance-output-json",
            str(tmp_path / "github-governance.json"),
            "--release-bundle-repository-hygiene-json",
            str(tmp_path / "repository-hygiene.json"),
            "--repository-hygiene-output-json",
            str(tmp_path / "repository-hygiene.json"),
            "--release-bundle-native-probe-factories-json",
            str(tmp_path / "native-probe-factories.json"),
            "--native-probe-factories-output-json",
            str(tmp_path / "native-probe-factories.json"),
            "--engine-launch-config-output-dir",
            str(tmp_path / "engine-launch-configs"),
            "--engine-launch-config-sglang-provider-factory",
            SGLANG_TEST_PROVIDER_FACTORY,
            "--release-bundle-require-complete-v1",
            "--release-bundle-overwrite",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    record = json.loads(plan_json.read_text(encoding="utf-8"))
    bundle_argv = record["commands"][-1]["argv"]

    assert exit_code == 0
    assert [command["name"] for command in record["commands"]][-8:] == [
        "inspect-github-governance",
        "inspect-repository-hygiene",
        "inspect-native-probe-factories",
        "write-vllm-engine-launch-config",
        "write-sglang-engine-launch-config",
        "preflight-release-evidence",
        "validate-release-evidence",
        "build-release-bundle",
    ]
    governance_argv = next(
        command["argv"] for command in record["commands"] if command["name"] == "inspect-github-governance"
    )
    hygiene_argv = next(
        command["argv"] for command in record["commands"] if command["name"] == "inspect-repository-hygiene"
    )
    native_argv = next(
        command["argv"] for command in record["commands"] if command["name"] == "inspect-native-probe-factories"
    )
    vllm_launch_argv = next(
        command["argv"] for command in record["commands"] if command["name"] == "write-vllm-engine-launch-config"
    )
    sglang_launch_argv = next(
        command["argv"] for command in record["commands"] if command["name"] == "write-sglang-engine-launch-config"
    )
    preflight_argv = next(
        command["argv"] for command in record["commands"] if command["name"] == "preflight-release-evidence"
    )
    assert record["release_bundle_output_dir"] == str(tmp_path / "release-bundle")
    assert record["github_governance_output_json"] == str(tmp_path / "github-governance.json")
    assert record["repository_hygiene_output_json"] == str(tmp_path / "repository-hygiene.json")
    assert record["native_probe_factories_output_json"] == str(tmp_path / "native-probe-factories.json")
    assert record["release_preflight_output_json"] == str(tmp_path / "release-inputs.json")
    assert record["engine_launch_config_output_dir"] == str(tmp_path / "engine-launch-configs")
    assert record["engine_launch_config_sglang_provider_factory"] == SGLANG_TEST_PROVIDER_FACTORY
    assert record["release_bundle"]["release_evidence_json"] == str(tmp_path / "release-evidence.json")
    assert record["release_bundle"]["preflight_json"] == str(tmp_path / "release-inputs.json")
    assert record["release_bundle"]["engine_actions_jsons"] == [
        str(tmp_path / "vllm-actions.json"),
        str(tmp_path / "sglang-actions.json"),
    ]
    assert record["release_bundle"]["engine_launch_config_jsons"] == [
        str(tmp_path / "engine-launch-configs" / "vllm-launch-config.json"),
        str(tmp_path / "engine-launch-configs" / "sglang-launch-config.json"),
    ]
    assert record["release_bundle"]["databricks_run_status_jsons"] == [
        str(tmp_path / "databricks-run-status-benchmark.json"),
        str(tmp_path / "databricks-run-status-storage.json"),
        str(tmp_path / "databricks-run-status-engine-probe.json"),
    ]
    assert record["release_bundle"]["compatibility_benchmark_jsons"] == [
        str(tmp_path / "g5-v1-benchmark.json")
    ]
    assert record["release_bundle"]["compatibility_databricks_run_status_jsons"] == [
        str(tmp_path / "g5-run-status.json")
    ]
    assert record["release_bundle"]["sglang_live_v1_benchmark_jsons"] == [
        str(tmp_path / "sglang-live-v1-benchmark.json")
    ]
    assert record["release_bundle"]["requirements_matrix_md"] == str(tmp_path / "v1-requirements-matrix.md")
    assert record["release_bundle"]["github_governance_json"] == str(tmp_path / "github-governance.json")
    assert record["release_bundle"]["repository_hygiene_json"] == str(tmp_path / "repository-hygiene.json")
    assert record["release_bundle"]["native_probe_factories_jsons"] == [
        str(tmp_path / "native-probe-factories.json")
    ]
    assert record["release_bundle"]["require_complete_v1"] is True
    assert governance_argv[:3] == [sys.executable, "-m", "document_kv_cache.github_governance"]
    assert governance_argv[governance_argv.index("--output-json") + 1] == str(tmp_path / "github-governance.json")
    assert hygiene_argv[:3] == [sys.executable, "-m", "document_kv_cache.repository_hygiene"]
    assert hygiene_argv[hygiene_argv.index("--repository-root") + 1] == "."
    assert hygiene_argv[hygiene_argv.index("--output-json") + 1] == str(tmp_path / "repository-hygiene.json")
    assert native_argv[:3] == [sys.executable, "-m", "document_kv_cache.native_probe_factories"]
    assert native_argv[native_argv.index("--output-json") + 1] == str(tmp_path / "native-probe-factories.json")
    assert vllm_launch_argv[:4] == [
        sys.executable,
        "-m",
        "document_kv_cache.engine_launch_config",
        "build-vllm",
    ]
    assert vllm_launch_argv[vllm_launch_argv.index("--output-json") + 1] == str(
        tmp_path / "engine-launch-configs" / "vllm-launch-config.json"
    )
    assert sglang_launch_argv[:4] == [
        sys.executable,
        "-m",
        "document_kv_cache.engine_launch_config",
        "build-sglang",
    ]
    assert sglang_launch_argv[sglang_launch_argv.index("--output-json") + 1] == str(
        tmp_path / "engine-launch-configs" / "sglang-launch-config.json"
    )
    assert sglang_launch_argv[sglang_launch_argv.index("--provider-factory") + 1] == (
        SGLANG_TEST_PROVIDER_FACTORY
    )
    assert preflight_argv[:3] == [sys.executable, "-m", "document_kv_cache.release_evidence"]
    assert "--preflight-only" in preflight_argv
    assert preflight_argv[preflight_argv.index("--preflight-output-json") + 1] == str(
        tmp_path / "release-inputs.json"
    )
    assert bundle_argv[:3] == [sys.executable, "-m", "document_kv_cache.release_bundle"]
    assert bundle_argv.count("--engine-probe-json") == 2
    assert bundle_argv[bundle_argv.index("--compatibility-benchmark-json") + 1] == str(
        tmp_path / "g5-v1-benchmark.json"
    )
    assert bundle_argv.count("--engine-actions-json") == 2
    assert bundle_argv.count("--engine-launch-config-json") == 2
    assert bundle_argv[bundle_argv.index("--output-dir") + 1] == str(tmp_path / "release-bundle")
    assert bundle_argv[bundle_argv.index("--preflight-json") + 1] == str(tmp_path / "release-inputs.json")
    assert bundle_argv.count("--preflight-json") == 1
    assert bundle_argv[bundle_argv.index("--requirements-matrix-md") + 1] == str(
        tmp_path / "v1-requirements-matrix.md"
    )
    assert bundle_argv.count("--requirements-matrix-md") == 1
    assert bundle_argv[bundle_argv.index("--github-governance-json") + 1] == str(
        tmp_path / "github-governance.json"
    )
    assert bundle_argv.count("--github-governance-json") == 1
    assert bundle_argv[bundle_argv.index("--repository-hygiene-json") + 1] == str(
        tmp_path / "repository-hygiene.json"
    )
    assert bundle_argv.count("--repository-hygiene-json") == 1
    assert bundle_argv[bundle_argv.index("--native-probe-factories-json") + 1] == str(
        tmp_path / "native-probe-factories.json"
    )
    assert bundle_argv[bundle_argv.index("--sglang-live-v1-benchmark-json") + 1] == str(
        tmp_path / "sglang-live-v1-benchmark.json"
    )
    assert "--require-complete-v1" in bundle_argv
    assert "--overwrite" in bundle_argv


def test_main_rejects_incomplete_strict_release_bundle_command(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--evidence-policy",
            "publication",
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "sglang-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "vllm-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "sglang-actions.json"),
            "--release-bundle-output-dir",
            str(tmp_path / "release-bundle"),
            "--release-bundle-require-complete-v1",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "strict V1 release bundle plans require" in record["error"]
    assert "preflight sidecar" in record["error"]
    assert "benchmark plan execution sidecar" in record["error"]
    assert "tested package wheel" in record["error"]
    assert "vLLM/SGLang engine launch config sidecars" in record["error"]
    assert "V1 requirements matrix" in record["error"]


def test_main_rejects_mismatched_generated_and_explicit_engine_launch_configs(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "sglang-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "vllm-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "sglang-actions.json"),
            "--release-bundle-output-dir",
            str(tmp_path / "release-bundle"),
            "--engine-launch-config-output-dir",
            str(tmp_path / "generated-launch-configs"),
            "--engine-launch-config-sglang-provider-factory",
            SGLANG_TEST_PROVIDER_FACTORY,
            "--release-bundle-engine-launch-config-json",
            str(tmp_path / "other-vllm-launch-config.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "engine_launch_config_jsons must match engine_launch_config_output_dir" in record["error"]


def test_main_generates_sglang_launch_config_with_builtin_provider_factory(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-launch-config-output-dir",
            str(tmp_path / "engine-launch-configs"),
            "--plan-output-json",
            str(tmp_path / "plan.json"),
        ]
    )

    capsys.readouterr()
    record = json.loads((tmp_path / "plan.json").read_text(encoding="utf-8"))

    assert exit_code == 0
    assert record["engine_launch_config_sglang_provider_factory"] == DOCUMENT_KV_HICACHE_PROVIDER_FACTORY
    sglang_launch_argv = next(
        command["argv"] for command in record["commands"] if command["name"] == "write-sglang-engine-launch-config"
    )
    assert sglang_launch_argv[sglang_launch_argv.index("--provider-factory") + 1] == (
        DOCUMENT_KV_HICACHE_PROVIDER_FACTORY
    )


def test_main_rejects_plan_output_json_colliding_with_generated_artifact(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-output-json",
            str(tmp_path / "results.json"),
            "--plan-output-json",
            str(tmp_path / "subdir" / ".." / "results.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "plan_output_json" in record["error"]
    assert "benchmark_output_json" in record["error"]


def test_main_rejects_plan_output_sh_colliding_with_release_bundle_output_dir(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-output-json",
            str(tmp_path / "storage.json"),
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
            "--evidence-policy",
            "publication",
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
            "--release-engine-probe-json",
            str(tmp_path / "sglang-probe.json"),
            "--release-engine-actions-json",
            str(tmp_path / "vllm-actions.json"),
            "--release-engine-actions-json",
            str(tmp_path / "sglang-actions.json"),
            "--release-bundle-output-dir",
            str(tmp_path / "release-bundle"),
            "--plan-output-sh",
            f"disk:{tmp_path / 'release-bundle'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "plan_output_sh" in record["error"]
    assert "release_bundle.output_dir" in record["error"]


def test_main_rejects_plan_output_json_and_shell_collisions(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--plan-output-json",
            str(tmp_path / "plan.json"),
            "--plan-output-sh",
            f"file:{tmp_path / 'plan.json'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "plan_output_json" in record["error"]
    assert "plan_output_sh" in record["error"]


def test_main_rejects_release_bundle_options_without_output_dir(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--release-bundle-package-wheel",
            str(tmp_path / "dist" / "cachet_kv-0.3.1-py3-none-any.whl"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--release-bundle-output-dir" in record["error"]


def test_main_uses_all_storage_readers_when_uc_root_is_explicit(tmp_path):
    plan_json = tmp_path / "plan.json"

    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "--plan-output-json",
            str(plan_json),
        ]
    )

    storage_argv = json.loads(plan_json.read_text(encoding="utf-8"))["commands"][-1]["argv"]

    assert exit_code == 0
    assert storage_argv.count("--reader") == 3
    assert "unity_catalog" in storage_argv
    assert "/Volumes/catalog/schema/volume/cachet-storage-benchmark" in storage_argv


def test_main_rejects_storage_options_without_workspace(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-uc-volume-root",
            "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--storage-benchmark-workspace-dir" in record["error"]


def test_main_rejects_benchmark_handoff_manifest_for_missing_raw_dataset(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-manifest-json",
            f"hotpotqa={tmp_path / 'handoffs' / 'hotpotqa-manifest.json'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--benchmark-handoff-manifest-json" in record["error"]
    assert "no raw dataset" in record["error"]


def test_main_rejects_benchmark_handoff_output_without_manifest(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-output-jsonl",
            f"biography={tmp_path / 'prepared' / 'biography.handoffs.jsonl'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--benchmark-handoff-output-jsonl requires --benchmark-handoff-manifest-json" in record["error"]


def test_main_rejects_benchmark_handoff_generation_options_without_factory(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-output-dir",
            str(tmp_path / "handoffs"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--benchmark-handoff-generator-factory" in record["error"]


def test_main_rejects_sglang_hicache_page_size_without_handoff_generator(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-backend",
            "sglang",
            "--benchmark-handoff-sglang-hicache-page-size",
            "16",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--benchmark-handoff-generator-factory" in record["error"]


def test_main_rejects_sglang_hicache_page_size_for_vllm_handoff_backend(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-generator-factory",
            "my_runtime.kv_generator:create_generator",
            "--benchmark-handoff-backend",
            "vllm",
            "--benchmark-handoff-sglang-hicache-page-size",
            "16",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "requires benchmark_handoff_backend='sglang'" in record["error"]


def test_main_rejects_benchmark_handoff_output_overwriting_prepared_jsonl(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--benchmark-handoff-manifest-json",
            f"biography={tmp_path / 'handoffs' / 'biography-manifest.json'}",
            "--benchmark-handoff-output-jsonl",
            f"biography={tmp_path / 'prepared' / 'biography.jsonl'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "handoff_jsonl must be distinct from prepared_jsonl" in record["error"]


def test_main_rejects_release_evidence_options_without_output(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--release-engine-probe-json",
            str(tmp_path / "vllm-probe.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--release-evidence-output-json" in record["error"]


def test_main_rejects_release_evidence_without_engine_probe_json(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--release-evidence-output-json",
            str(tmp_path / "release-evidence.json"),
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--release-engine-probe-json" in record["error"]
    assert "planned engine probes" in record["error"]


def test_main_rejects_incomplete_planned_engine_probe_options(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-handoff-json",
            f"vllm={tmp_path / 'handoff.json'}",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'probe.json'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--engine-probe-factory" in record["error"]


def test_main_rejects_builtin_engine_probe_factories_without_handoff(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-use-builtin-factories",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--engine-probe-handoff-json" in record["error"]


def test_main_rejects_engine_probe_fixture_payload_mode_without_fixture_dir(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-handoff-json",
            f"vllm={tmp_path / 'handoff.json'}",
            "--engine-probe-factory",
            "vllm=vllm_probe:factory",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'probe.json'}",
            "--engine-probe-fixture-payload-mode",
            "vllm=merged",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--engine-probe-fixture-payload-mode" in record["error"]


def test_main_rejects_engine_probe_fixture_with_conflicting_handoff_json(capsys, tmp_path):
    fixture_dir = tmp_path / "vllm-fixture"
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-handoff-json",
            f"vllm={tmp_path / 'custom-handoff.json'}",
            "--engine-probe-fixture-output-dir",
            f"vllm={fixture_dir}",
            "--engine-probe-factory",
            "vllm=vllm_probe:factory",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'probe.json'}",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "must match the derived fixture handoff path" in record["error"]


def test_main_rejects_unplanned_explicit_factory_with_builtin_engine_probe_factories(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-handoff-json",
            f"vllm={tmp_path / 'handoff.json'}",
            "--engine-probe-output-json",
            f"vllm={tmp_path / 'probe.json'}",
            "--engine-probe-factory",
            "sglang=sglang_probe:factory",
            "--engine-probe-use-builtin-factories",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--engine-probe-factory" in record["error"]
    assert "extra=['sglang']" in record["error"]


def test_main_rejects_engine_probe_options_without_handoff(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--engine-probe-factory",
            "vllm=probe:factory",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "--engine-probe-handoff-json" in record["error"]


def test_main_rejects_explicit_uc_reader_without_uc_root(capsys, tmp_path):
    exit_code = main(
        [
            "--raw-dataset",
            f"biography={tmp_path / 'raw' / 'biography.jsonl'}",
            "--prepared-dir",
            str(tmp_path / "prepared"),
            "--base-url",
            "http://localhost:8000",
            "--allow-partial",
            "--storage-benchmark-workspace-dir",
            "/local_disk0/cachet-storage-benchmark",
            "--storage-benchmark-reader",
            "unity_catalog",
        ]
    )

    record = json.loads(capsys.readouterr().out)

    assert exit_code == 1
    assert record["ok"] is False
    assert "uc_volume_root" in record["error"]
