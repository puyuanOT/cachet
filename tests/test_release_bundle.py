import base64
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import tomllib
import zipfile
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pytest

import document_kv_cache.release_bundle as public_release_bundle
from document_kv_cache.artifact_identity import ArtifactIdentity
from document_kv_cache.benchmark_gates import BENCHMARK_EVIDENCE_GATE_RECORD_TYPE, CacheStateAttestation
from document_kv_cache.benchmark_runner import (
    BENCHMARK_RUN_RECORD_TYPE,
    BenchmarkGeneration,
    BenchmarkManifestContext,
    benchmark_run_result_to_record,
    run_benchmark_suite,
)
from document_kv_cache.benchmarks import (
    CACHE_REUSE_ARM,
    DOCUMENT_KV_ARTIFACT_ID_PARAM,
    DOCUMENT_KV_CACHE_METHOD_PARAM,
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DOCUMENT_KV_REQUEST_ID_PARAM,
    SUPPORTED_V1_DATASETS,
    BenchmarkExample,
    BenchmarkSuite,
    baseline_prefill_arm,
    final_answer_measurement_metadata,
    method_benchmark_arm,
)
from document_kv_cache.benchmark_plan_executor import (
    BENCHMARK_PLAN_EXECUTION_RECORD_TYPE,
    BENCHMARK_PLAN_SOURCE_RECORD_TYPE,
)
from document_kv_cache.databricks_runs import (
    DATABRICKS_RUN_STATUS_RECORD_TYPE,
    DATABRICKS_RUN_SUBMIT_PAYLOAD_RECORD_TYPE,
)
from document_kv_cache.dependency_freshness import (
    DEPENDENCY_FRESHNESS_RECORD_TYPE,
    dependency_freshness_record_issues,
)
from document_kv_cache.databricks_storage_benchmark_job import (
    DEFAULT_DATABRICKS_STORAGE_BENCHMARK_PURPOSE,
    DEFAULT_DATABRICKS_STORAGE_BENCHMARK_TASK_KEY,
)
from document_kv_cache.databricks_vllm_smoke_job import (
    DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
    DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY,
)
from document_kv_cache.engine_adapters import (
    ENGINE_ADAPTER_HANDOFF_RECORD_TYPE,
    ENGINE_ADAPTER_HANDOFF_SCHEMA_VERSION,
    EngineKVBindAction,
    EngineKVConnectorActions,
    EngineKVConnectorProbeResult,
    EngineKVReleaseAction,
    EngineKVReservationAction,
    EngineKVSegmentCopyAction,
    PayloadMode,
    ServingBackend,
)
from document_kv_cache.engine_adapters import (
    engine_kv_connector_actions_to_record,
    engine_kv_connector_probe_result_to_record,
)
from document_kv_cache.engine_probe import (
    ENGINE_KV_PROBE_METADATA_SERVING_ENGINE_PACKAGE,
    ENGINE_KV_PROBE_METADATA_SERVING_ENGINE_VERSION,
)
from document_kv_cache.engine_launch_config import (
    DEFAULT_SGLANG_DOCUMENT_KV_PROVIDER_FACTORY,
    DEFAULT_VLLM_DOCUMENT_KV_PROVIDER_FACTORY,
)
from document_kv_cache.github_governance import GITHUB_REPOSITORY_GOVERNANCE_RECORD_TYPE
from document_kv_cache.model_profiles import layout_for_model
from document_kv_cache.methods import method_spec
from document_kv_cache.native_probe_factories import (
    NATIVE_PROBE_FACTORIES_RECORD_TYPE,
    SGLANG_NATIVE_PROBE_FACTORY,
    VLLM_NATIVE_PROBE_FACTORY,
    native_probe_adapter_contract_to_record,
    native_probe_runtime_contract_to_record,
)
from document_kv_cache.quality_v2 import (
    QUALITY_V2_PROMPT_TEMPLATE_VERSION,
    extract_first_final_answer,
    quality_v2_scorer_registry,
)
from document_kv_cache.release_bundle import (
    RELEASE_BUNDLE_MANIFEST_FILENAME,
    RELEASE_BUNDLE_RECORD_TYPE,
    STRICT_V1_RELEASE_REQUIRED_ARTIFACTS,
    STRICT_V1_RELEASE_REQUIRED_DATABRICKS_PURPOSES,
    STRICT_V1_RELEASE_REQUIRED_NATIVE_PROBE_FACTORY_SUPPORT,
    ReleaseBundle,
    ReleaseBundleArtifact,
    build_release_bundle,
    release_bundle_to_record,
)
from document_kv_cache.repository_hygiene import (
    FORBIDDEN_TRACKED_ARTIFACT_PATTERNS,
    REPOSITORY_HYGIENE_RECORD_TYPE,
    REQUIRED_GITIGNORE_PATTERNS,
)
from document_kv_cache.release_evidence import (
    SGLANG_LIVE_BENCHMARK_RECORD_TYPE,
    SGLANG_LIVE_V1_BENCHMARK_SCOPE,
    evaluate_release_evidence_files,
    inspect_release_evidence_input_files,
    release_evidence_to_record,
    write_release_evidence_input_status_json,
    write_release_evidence_json,
)
from document_kv_cache.serving_env import serving_environment_profile, serving_environment_profile_to_record
from document_kv_cache.storage_benchmark import STORAGE_BENCHMARK_RECORD_TYPE
from document_kv_cache.workflow import SourceDocument


REPO_ROOT = Path(__file__).resolve().parents[1]


def _parser_action(parser, option):
    for action in parser._actions:
        if option in action.option_strings:
            return action
    raise AssertionError(f"missing parser option {option}")


def test_build_release_bundle_copies_artifacts_and_writes_checksummed_manifest(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        release_evidence_json=artifacts["evidence"],
        preflight_json=artifacts["preflight"],
        output_dir=bundle_dir,
    )
    record = json.loads((bundle_dir / RELEASE_BUNDLE_MANIFEST_FILENAME).read_text(encoding="utf-8"))

    assert record == release_bundle_to_record(bundle)
    assert record["record_type"] == RELEASE_BUNDLE_RECORD_TYPE
    assert record["ok"] is True
    assert record["artifact_count"] == 8
    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "storage_benchmark",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "release_evidence",
        "preflight",
    ]
    assert [artifact.get("backend") for artifact in record["artifacts"][2:6]] == [
        "vllm",
        "sglang",
        "vllm",
        "sglang",
    ]

    for artifact in record["artifacts"]:
        source_payload = Path(artifact["source_path"]).read_bytes()
        bundled_payload = (bundle_dir / artifact["bundled_path"]).read_bytes()
        assert bundled_payload == source_payload
        assert artifact["size_bytes"] == len(source_payload)
        assert artifact["sha256"] == hashlib.sha256(source_payload).hexdigest()


def test_build_release_bundle_can_include_non_default_compatibility_benchmark(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    compatibility_benchmark = _write_json(
        source_dir / "g5-v1-benchmark.json",
        _v1_record(ok=True, hardware_target="aws-g5-a10g"),
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        compatibility_benchmark_jsons=(compatibility_benchmark,),
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        release_evidence_json=artifacts["evidence"],
        preflight_json=artifacts["preflight"],
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "compatibility_benchmark",
        "storage_benchmark",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "release_evidence",
        "preflight",
    ]
    compatibility_artifact = record["artifacts"][1]
    assert compatibility_artifact["record_type"] == BENCHMARK_RUN_RECORD_TYPE
    assert compatibility_artifact["bundled_path"] == "compatibility_benchmark_02_aws-g5-a10g.json"
    bundled_record = json.loads((bundle_dir / compatibility_artifact["bundled_path"]).read_text(encoding="utf-8"))
    assert bundled_record["suite"]["hardware_target"] == "aws-g5-a10g"


def test_build_release_bundle_can_include_sglang_live_v1_benchmark(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    sglang_live_v1_benchmark = _write_json(
        source_dir / "sglang-live-v1-benchmark.json",
        _sglang_live_v1_benchmark_record(ok=True),
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        sglang_live_v1_benchmark_jsons=(sglang_live_v1_benchmark,),
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        release_evidence_json=artifacts["evidence"],
        preflight_json=artifacts["preflight"],
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "sglang_live_v1_benchmark",
        "storage_benchmark",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "release_evidence",
        "preflight",
    ]
    sglang_artifact = record["artifacts"][1]
    assert sglang_artifact["record_type"] == SGLANG_LIVE_BENCHMARK_RECORD_TYPE
    assert sglang_artifact["bundled_path"] == (
        "sglang_live_v1_benchmark_02_sglang-prepared-v1-g6-test.json"
    )
    bundled_record = json.loads((bundle_dir / sglang_artifact["bundled_path"]).read_text(encoding="utf-8"))
    assert bundled_record["suite"]["scope"] == SGLANG_LIVE_V1_BENCHMARK_SCOPE
    assert len(bundled_record["cache_hit_validations"]) == 8


def test_build_release_bundle_rejects_invalid_sglang_live_v1_benchmark(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    invalid_record = _sglang_live_v1_benchmark_record(ok=True)
    invalid_record["suite"]["release_v1_suite"] = False
    invalid_record["cache_hit_validations"][0]["ok"] = False
    invalid_record["cache_hit_validations"][0]["issue"] = "cache miss"
    invalid_record["cache_hit_validations"][0]["cache_request_cached_tokens"] = 0
    invalid_sglang_live_v1_benchmark = _write_json(
        source_dir / "invalid-sglang-live-v1-benchmark.json",
        invalid_record,
    )

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            sglang_live_v1_benchmark_jsons=(invalid_sglang_live_v1_benchmark,),
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            output_dir=tmp_path / "invalid-sglang-live-v1-bundle",
        )

    error = str(exc_info.value)
    assert "SGLang live V1 benchmark suite release_v1_suite must be true" in error
    assert "cache_hit_validations[0].ok must be true" in error
    assert "cache_request_cached_tokens must be a positive integer" in error


def test_build_release_bundle_rejects_default_target_as_compatibility_benchmark(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    default_target_benchmark = _write_json(
        source_dir / "default-target-v1-benchmark.json",
        _v1_record(ok=True, hardware_target="aws-g6-l4"),
    )

    with pytest.raises(ValueError, match="compatibility benchmark hardware_target must not"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            compatibility_benchmark_jsons=(default_target_benchmark,),
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            output_dir=tmp_path / "default-target-compatibility-bundle",
        )


def test_build_release_bundle_rejects_non_release_ready_compatibility_benchmark(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    stale_compatibility_benchmark = _write_json(
        source_dir / "stale-g5-v1-benchmark.json",
        _v1_record(ok=False, hardware_target="aws-g5-a10g"),
    )

    with pytest.raises(ValueError, match="compatibility benchmark evidence: v1 benchmark evidence"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            compatibility_benchmark_jsons=(stale_compatibility_benchmark,),
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            output_dir=tmp_path / "stale-compatibility-bundle",
        )


def test_build_release_bundle_can_include_compatibility_databricks_status(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    compatibility_benchmark = _write_json(
        source_dir / "g5-v1-benchmark.json",
        _v1_record(ok=True, hardware_target="aws-g5-a10g"),
    )
    compatibility_status = _write_json(
        source_dir / "g5-run-status.json",
        _databricks_run_status_cli_record(
            succeeded=True,
            purpose=DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
            run_name="cachet-g5-compatibility",
            task_key=DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY,
            node_type_id="g5.8xlarge",
        ),
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        compatibility_benchmark_jsons=(compatibility_benchmark,),
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        release_evidence_json=artifacts["evidence"],
        preflight_json=artifacts["preflight"],
        compatibility_databricks_run_status_jsons=(compatibility_status,),
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    status_artifact = record["artifacts"][-1]
    assert status_artifact["role"] == "compatibility_databricks_run_status"
    assert status_artifact["record_type"] == DATABRICKS_RUN_STATUS_RECORD_TYPE
    assert status_artifact["bundled_path"] == "compatibility_databricks_run_status_10_aws-g5-a10g.json"
    bundled_record = json.loads((bundle_dir / status_artifact["bundled_path"]).read_text(encoding="utf-8"))
    assert bundled_record["summary"]["submit_payload"]["node_type_ids"] == ["g5.8xlarge"]


def test_build_release_bundle_can_include_dependency_freshness(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    dependency_freshness = _write_json(
        source_dir / "dependency-freshness.json",
        _dependency_freshness_record(ok=True),
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        dependency_freshness_json=dependency_freshness,
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    artifact = record["artifacts"][-1]
    assert artifact["role"] == "dependency_freshness"
    assert artifact["record_type"] == DEPENDENCY_FRESHNESS_RECORD_TYPE
    assert artifact["bundled_path"] == "dependency_freshness.json"
    bundled_record = json.loads((bundle_dir / "dependency_freshness.json").read_text(encoding="utf-8"))
    assert dependency_freshness_record_issues(bundled_record) == ()


def test_build_release_bundle_rejects_invalid_dependency_freshness(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    failed_freshness = _write_json(
        source_dir / "failed-dependency-freshness.json",
        _dependency_freshness_record(ok=False),
    )

    with pytest.raises(ValueError, match="dependency freshness sidecar ok must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            dependency_freshness_json=failed_freshness,
            output_dir=tmp_path / "failed-dependency-freshness-bundle",
        )

    weak_runtime_reason_record = _dependency_freshness_record(ok=True)
    weak_runtime_reason_record["runtime_pins"][1]["allow_reason"] = "temporary hold"
    weak_runtime_reason = _write_json(
        source_dir / "weak-runtime-reason-dependency-freshness.json",
        weak_runtime_reason_record,
    )
    with pytest.raises(ValueError, match=r"runtime_pins\[1\]\.allow_reason"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            dependency_freshness_json=weak_runtime_reason,
            output_dir=tmp_path / "weak-runtime-reason-dependency-freshness-bundle",
        )


def test_build_release_bundle_rejects_non_benchmark_compatibility_databricks_status(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    compatibility_benchmark = _write_json(
        source_dir / "g5-v1-benchmark.json",
        _v1_record(ok=True, hardware_target="aws-g5-a10g"),
    )
    storage_status = _write_json(
        source_dir / "g5-storage-run-status.json",
        _databricks_run_status_cli_record(
            succeeded=True,
            purpose=DEFAULT_DATABRICKS_STORAGE_BENCHMARK_PURPOSE,
            run_name="cachet-g5-storage",
            task_key=DEFAULT_DATABRICKS_STORAGE_BENCHMARK_TASK_KEY,
            node_type_id="g5.8xlarge",
        ),
    )

    with pytest.raises(ValueError, match="must contain exactly one V1 benchmark task"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            compatibility_benchmark_jsons=(compatibility_benchmark,),
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            compatibility_databricks_run_status_jsons=(storage_status,),
            output_dir=tmp_path / "non-benchmark-compatibility-status-bundle",
        )


def test_build_release_bundle_rejects_default_target_compatibility_databricks_status(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    compatibility_benchmark = _write_json(
        source_dir / "g5-v1-benchmark.json",
        _v1_record(ok=True, hardware_target="aws-g5-a10g"),
    )
    default_target_status = _write_json(
        source_dir / "g6-run-status.json",
        _databricks_run_status_cli_record(succeeded=True, node_type_id="g6.8xlarge"),
    )

    with pytest.raises(ValueError, match="compatibility Databricks run status hardware_target"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            compatibility_benchmark_jsons=(compatibility_benchmark,),
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            compatibility_databricks_run_status_jsons=(default_target_status,),
            output_dir=tmp_path / "default-target-compatibility-status-bundle",
        )


def test_build_release_bundle_rejects_unmatched_compatibility_databricks_status(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    compatibility_status = _write_json(
        source_dir / "g5-run-status.json",
        _databricks_run_status_cli_record(succeeded=True, node_type_id="g5.8xlarge"),
    )

    with pytest.raises(ValueError, match="must match a bundled compatibility benchmark"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            compatibility_databricks_run_status_jsons=(compatibility_status,),
            output_dir=tmp_path / "unmatched-compatibility-status-bundle",
        )


def test_build_release_bundle_plan_execution_stays_out_of_release_sidecar_matching(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    plan_execution = _write_json(source_dir / "plan-execution.json", _plan_execution_record(ok=True))

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        release_evidence_json=artifacts["evidence"],
        preflight_json=artifacts["preflight"],
        plan_execution_jsons=(plan_execution,),
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "storage_benchmark",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "release_evidence",
        "preflight",
        "plan_execution",
    ]
    assert record["artifacts"][-1]["record_type"] == BENCHMARK_PLAN_EXECUTION_RECORD_TYPE


def test_build_release_bundle_rejects_plan_execution_sidecars_with_extra_keys(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    raw_execution_record = _plan_execution_record(ok=True)
    raw_execution_record["debug"] = {"accepted": False}
    raw_execution_path = _write_json(tmp_path / "raw-plan-execution.json", raw_execution_record)
    raw_command_record = _plan_execution_record(ok=True)
    raw_command_record["commands"][0]["debug"] = {"accepted": False}
    raw_command_path = _write_json(tmp_path / "raw-plan-command.json", raw_command_record)
    raw_plan_source_record = _plan_execution_record(ok=True)
    raw_plan_source_record["plan_source"]["debug"] = {"accepted": False}
    raw_plan_source_path = _write_json(tmp_path / "raw-plan-source.json", raw_plan_source_record)

    for plan_execution_path, error_match, bundle_name in (
        (
            raw_execution_path,
            "benchmark plan execution sidecar has unsupported keys",
            "raw-plan-execution-bundle",
        ),
        (
            raw_command_path,
            r"benchmark plan execution sidecar commands\[0\] has unsupported keys",
            "raw-plan-command-bundle",
        ),
        (
            raw_plan_source_path,
            "benchmark plan execution sidecar plan_source has unsupported keys",
            "raw-plan-source-bundle",
        ),
    ):
        with pytest.raises(ValueError, match=error_match):
            build_release_bundle(
                v1_benchmark_json=artifacts["v1"],
                storage_benchmark_json=artifacts["storage"],
                engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
                engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
                plan_execution_jsons=(plan_execution_path,),
                output_dir=tmp_path / bundle_name,
            )


def test_build_release_bundle_rejects_plan_execution_command_count_mismatch(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    mismatched_record = _plan_execution_record(ok=True)
    mismatched_record["plan_source"]["command_count"] = len(mismatched_record["commands"]) + 1
    mismatched_path = _write_json(tmp_path / "mismatched-plan-command-count.json", mismatched_record)

    with pytest.raises(ValueError, match=r"plan_source\.command_count must match commands length"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            plan_execution_jsons=(mismatched_path,),
            output_dir=tmp_path / "mismatched-plan-command-count-bundle",
        )


def test_build_release_bundle_rejects_non_executed_plan_execution_commands(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    skipped_record = _plan_execution_record(ok=True)
    skipped_record["commands"][0]["name"] = ""
    skipped_record["commands"][0]["argv"] = []
    skipped_record["commands"][0]["skipped"] = True
    skipped_path = _write_json(tmp_path / "skipped-plan-command.json", skipped_record)

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            plan_execution_jsons=(skipped_path,),
            output_dir=tmp_path / "skipped-plan-command-bundle",
        )

    error = str(exc_info.value)
    assert "benchmark plan execution sidecar commands[0].name must be a non-empty string" in error
    assert "benchmark plan execution sidecar commands[0].argv must be a non-empty array" in error
    assert "benchmark plan execution sidecar commands[0].skipped must be false" in error


def test_build_release_bundle_non_strict_allows_plan_source_without_plan_target(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    targetless_record = _plan_execution_record(ok=True)
    for field_name in ("plan_version", "suite_id", "model_id", "hardware_target", "command_count"):
        targetless_record["plan_source"].pop(field_name)
    targetless_plan = _write_json(source_dir / "targetless-plan-execution.json", targetless_record)

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        plan_execution_jsons=(targetless_plan,),
        output_dir=tmp_path / "non-strict-targetless-plan-source-bundle",
    )
    record = release_bundle_to_record(bundle)

    plan_artifact = next(artifact for artifact in record["artifacts"] if artifact["role"] == "plan_execution")
    assert plan_artifact["record_type"] == BENCHMARK_PLAN_EXECUTION_RECORD_TYPE


def test_build_release_bundle_databricks_status_stays_out_of_release_sidecar_matching(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    run_status = _write_json(
        source_dir / "databricks-run-status.json",
        _databricks_run_status_cli_record(succeeded=True),
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        release_evidence_json=artifacts["evidence"],
        preflight_json=artifacts["preflight"],
        databricks_run_status_jsons=(run_status,),
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "storage_benchmark",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "release_evidence",
        "preflight",
        "databricks_run_status",
    ]
    status_artifact = record["artifacts"][-1]
    assert status_artifact["record_type"] == DATABRICKS_RUN_STATUS_RECORD_TYPE
    assert status_artifact["bundled_path"] == "databricks_run_status_09.json"
    bundled_record = json.loads((bundle_dir / status_artifact["bundled_path"]).read_text(encoding="utf-8"))
    assert bundled_record["summary"]["succeeded"] is True


def test_build_release_bundle_can_include_package_wheel_pr_evidence_and_github_governance(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    package_wheel = _write_wheel(source_dir / "cachet_kv-0.3.0-py3-none-any.whl")
    plan_execution = _write_json(source_dir / "plan-execution.json", _plan_execution_record(ok=True))
    pr_evidence = _write_json(source_dir / "pr-evidence.json", _pr_evidence_record(ok=True))
    github_governance_record = _github_governance_cli_record(ok=True)
    github_governance_record["summary"]["open_pull_requests"].update(
        {
            "total_count": 1,
            "allowed_numbers": [129],
            "allowed_count": 1,
            "allowed": [
                {
                    "number": 129,
                    "title": "Require Cachet repository branding evidence",
                    "draft": False,
                    "html_url": "https://github.com/owner/cachet/pull/129",
                    "head_ref": "require-cachet-branding",
                    "base_ref": "main",
                }
            ],
        }
    )
    github_governance = _write_json(source_dir / "github-governance.json", github_governance_record)
    repository_hygiene = _write_json(source_dir / "repository-hygiene.json", _repository_hygiene_record(ok=True))
    requirements_matrix = _write_requirements_matrix(source_dir / "v1-requirements-matrix.md")

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        plan_execution_jsons=(plan_execution,),
        package_wheel=package_wheel,
        pr_evidence_jsons=(pr_evidence,),
        requirements_matrix_md=requirements_matrix,
        github_governance_json=github_governance,
        repository_hygiene_json=repository_hygiene,
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "storage_benchmark",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "plan_execution",
        "package_wheel",
        "pr_evidence",
        "requirements_matrix",
        "github_governance",
        "repository_hygiene",
    ]
    execution_artifact = record["artifacts"][6]
    wheel_artifact = record["artifacts"][7]
    pr_artifact = record["artifacts"][8]
    matrix_artifact = record["artifacts"][9]
    github_artifact = record["artifacts"][10]
    hygiene_artifact = record["artifacts"][11]
    assert execution_artifact["record_type"] == BENCHMARK_PLAN_EXECUTION_RECORD_TYPE
    assert json.loads((bundle_dir / execution_artifact["bundled_path"]).read_text(encoding="utf-8"))["ok"] is True
    assert wheel_artifact["bundled_path"] == package_wheel.name
    assert "record_type" not in wheel_artifact
    assert wheel_artifact["package_name"] == "cachet-kv"
    assert wheel_artifact["package_version"] == "0.3.0"
    assert (bundle_dir / wheel_artifact["bundled_path"]).read_bytes() == package_wheel.read_bytes()
    assert pr_artifact["record_type"] == "document_kv.pr_evidence.v2"
    assert json.loads((bundle_dir / pr_artifact["bundled_path"]).read_text(encoding="utf-8"))["ok"] is True
    assert matrix_artifact["bundled_path"] == "v1_requirements_matrix.md"
    assert "record_type" not in matrix_artifact
    assert (bundle_dir / matrix_artifact["bundled_path"]).read_text(encoding="utf-8") == requirements_matrix.read_text(
        encoding="utf-8"
    )
    assert github_artifact["record_type"] == GITHUB_REPOSITORY_GOVERNANCE_RECORD_TYPE
    assert github_artifact["bundled_path"] == "github_governance.json"
    bundled_governance = json.loads((bundle_dir / github_artifact["bundled_path"]).read_text(encoding="utf-8"))
    assert bundled_governance["ok"] is True
    assert bundled_governance["summary"]["open_pull_requests"]["allowed"][0]["number"] == 129
    assert hygiene_artifact["record_type"] == REPOSITORY_HYGIENE_RECORD_TYPE
    assert hygiene_artifact["bundled_path"] == "repository_hygiene.json"
    assert json.loads((bundle_dir / hygiene_artifact["bundled_path"]).read_text(encoding="utf-8"))["ok"] is True


def test_build_release_bundle_rejects_pr_evidence_for_different_github_repository(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    foreign_pr_evidence_record = _pr_evidence_record(ok=True)
    foreign_pr_evidence_record["pull_request_url"] = "https://github.com/other/cachet-kv/pull/123"
    foreign_pr_evidence = _write_json(source_dir / "foreign-pr-evidence.json", foreign_pr_evidence_record)
    github_governance = _write_json(source_dir / "github-governance.json", _github_governance_cli_record(ok=True))

    with pytest.raises(ValueError, match="pull_request_url repository"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            pr_evidence_jsons=(foreign_pr_evidence,),
            github_governance_json=github_governance,
            output_dir=tmp_path / "foreign-pr-evidence-bundle",
        )


def test_build_release_bundle_accepts_zero_required_approvals_in_github_governance(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    github_governance_record = _github_governance_cli_record(ok=True)
    github_governance_record["summary"]["branch_protection"]["required_pull_request_reviews"] = {
        "dismiss_stale_reviews": True,
        "require_last_push_approval": False,
        "required_approving_review_count": 0,
    }
    github_governance = _write_json(tmp_path / "zero-approval-github-governance.json", github_governance_record)

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        github_governance_json=github_governance,
        output_dir=tmp_path / "zero-approval-bundle",
    )

    assert "github_governance" in {artifact.role for artifact in bundle.artifacts}


@pytest.mark.parametrize(
    ("pull_request_reviews", "message"),
    [
        (
            {"dismiss_stale_reviews": True, "require_last_push_approval": True, "required_approving_review_count": 2},
            "required_approving_review_count must be 0 or 1",
        ),
        (
            {"dismiss_stale_reviews": True, "require_last_push_approval": True, "required_approving_review_count": True},
            "required_approving_review_count must be 0 or 1",
        ),
        (
            {"dismiss_stale_reviews": True, "require_last_push_approval": False, "required_approving_review_count": 0.0},
            "required_approving_review_count must be 0 or 1",
        ),
        (
            {"dismiss_stale_reviews": None, "require_last_push_approval": None, "required_approving_review_count": None},
            "required_approving_review_count must be 0 or 1",
        ),
        (
            {"dismiss_stale_reviews": True, "require_last_push_approval": False, "required_approving_review_count": 1},
            "require_last_push_approval must be true when one approving review is required",
        ),
    ],
)
def test_build_release_bundle_rejects_unsupported_github_approval_rules(tmp_path, pull_request_reviews, message):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    github_governance_record = _github_governance_cli_record(ok=True)
    github_governance_record["summary"]["branch_protection"]["required_pull_request_reviews"] = pull_request_reviews
    github_governance = _write_json(tmp_path / "approval-github-governance.json", github_governance_record)

    with pytest.raises(ValueError, match=message):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=github_governance,
            output_dir=tmp_path / "approval-bundle",
        )


def test_build_release_bundle_rejects_inconsistent_allowed_open_pull_request_summary(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    github_governance_record = _github_governance_cli_record(ok=True)
    github_governance_record["summary"]["open_pull_requests"].update(
        {
            "total_count": 1,
            "allowed_numbers": [129],
            "allowed_count": 2,
            "allowed": [
                {
                    "number": 129,
                    "title": "Require Cachet repository branding evidence",
                    "draft": False,
                    "html_url": "https://github.com/owner/cachet/pull/129",
                    "head_ref": "require-cachet-branding",
                    "base_ref": "main",
                }
            ],
        }
    )
    github_governance = _write_json(tmp_path / "github-governance.json", github_governance_record)

    with pytest.raises(ValueError, match="open_pull_requests.allowed_count must match allowed length"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=github_governance,
            output_dir=tmp_path / "bundle",
        )


def test_build_release_bundle_rejects_missing_allowed_open_pull_request_summary(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    github_governance_record = _github_governance_cli_record(ok=True)
    github_governance_record["summary"]["open_pull_requests"].update(
        {
            "total_count": 1,
            "allowed_numbers": [129],
            "allowed_count": 0,
            "allowed": [],
            "unexpected_count": 0,
            "unexpected": [],
        }
    )
    github_governance = _write_json(tmp_path / "github-governance.json", github_governance_record)

    with pytest.raises(ValueError, match="open_pull_requests.total_count must equal allowed_count plus unexpected_count"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=github_governance,
            output_dir=tmp_path / "bundle",
        )


def test_build_release_bundle_rejects_mismatched_allowed_open_pull_request_summary_number(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    github_governance_record = _github_governance_cli_record(ok=True)
    github_governance_record["summary"]["open_pull_requests"].update(
        {
            "total_count": 1,
            "allowed_numbers": [129],
            "allowed_count": 1,
            "allowed": [
                {
                    "number": 999,
                    "title": "Different pull request",
                    "draft": False,
                    "html_url": "https://github.com/owner/cachet/pull/999",
                    "head_ref": "different-pr",
                    "base_ref": "main",
                }
            ],
            "unexpected_count": 0,
            "unexpected": [],
        }
    )
    github_governance = _write_json(tmp_path / "github-governance.json", github_governance_record)

    with pytest.raises(ValueError, match="open_pull_requests.allowed numbers must be listed in allowed_numbers"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=github_governance,
            output_dir=tmp_path / "bundle",
        )


def test_build_release_bundle_rejects_malformed_allowed_open_pull_request_numbers(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    github_governance_record = _github_governance_cli_record(ok=True)
    github_governance_record["summary"]["open_pull_requests"].update(
        {
            "total_count": 1,
            "allowed_numbers": [129, "x"],
            "allowed_count": 1,
            "allowed": [
                {
                    "number": 129,
                    "title": "Require Cachet repository branding evidence",
                    "draft": False,
                    "html_url": "https://github.com/owner/cachet/pull/129",
                    "head_ref": "require-cachet-branding",
                    "base_ref": "main",
                }
            ],
            "unexpected_count": 0,
            "unexpected": [],
        }
    )
    github_governance = _write_json(tmp_path / "github-governance.json", github_governance_record)

    with pytest.raises(ValueError, match="open_pull_requests.allowed_numbers must be an array"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=github_governance,
            output_dir=tmp_path / "bundle",
        )


def test_build_release_bundle_rejects_pr_evidence_sidecars_with_extra_keys(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    raw_pr_evidence_record = _pr_evidence_record(ok=True)
    raw_pr_evidence_record["debug"] = {"accepted": False}
    raw_pr_evidence = _write_json(tmp_path / "raw-pr-evidence.json", raw_pr_evidence_record)

    with pytest.raises(ValueError, match="PR evidence sidecar has unsupported keys"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            pr_evidence_jsons=(raw_pr_evidence,),
            output_dir=tmp_path / "raw-pr-evidence-bundle",
        )


def test_build_release_bundle_accepts_pep440_equivalent_wheel_version_spellings(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    package_wheel = _write_wheel(
        source_dir / "cachet_kv-1.0_post1-py3-none-any.whl",
        metadata_version="1.0.post1",
        dist_info_prefix="cachet_kv-1.0_post1.dist-info",
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        package_wheel=package_wheel,
        output_dir=tmp_path / "bundle",
    )
    record = release_bundle_to_record(bundle)

    wheel_artifact = next(artifact for artifact in record["artifacts"] if artifact["role"] == "package_wheel")
    assert wheel_artifact["bundled_path"] == package_wheel.name
    assert wheel_artifact["package_name"] == "cachet-kv"
    assert wheel_artifact["package_version"] == "1.0.post1"


def test_build_release_bundle_accepts_normalized_wheel_metadata_name(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    package_wheel = _write_wheel(
        source_dir / "cachet_kv-0.3.0-py3-none-any.whl",
        metadata_name="Cachet_KV",
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        package_wheel=package_wheel,
        output_dir=tmp_path / "bundle",
    )
    record = release_bundle_to_record(bundle)

    wheel_artifact = next(artifact for artifact in record["artifacts"] if artifact["role"] == "package_wheel")
    assert wheel_artifact["bundled_path"] == package_wheel.name
    assert wheel_artifact["package_name"] == "cachet-kv"
    assert wheel_artifact["package_version"] == "0.3.0"


def test_build_release_bundle_strict_v1_rejects_incomplete_release_artifact_set(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)

    with pytest.raises(ValueError, match="require_complete_v1 must be boolean"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            output_dir=tmp_path / "strict-invalid-flag-bundle",
            require_complete_v1=1,  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match="Strict V1 release bundle requires .*preflight sidecar"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            release_evidence_json=artifacts["evidence"],
            output_dir=tmp_path / "strict-incomplete-bundle",
            require_complete_v1=True,
        )


def test_build_release_bundle_strict_v1_accepts_complete_release_artifact_set(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir)
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)

    with pytest.raises(ValueError, match="storage-reader benchmark Databricks run-status evidence"):
        build_release_bundle(
            **{**release_kwargs, "databricks_run_status_jsons": run_statuses[:1]},
            output_dir=tmp_path / "strict-missing-databricks-purpose-bundle",
            require_complete_v1=True,
        )

    wrong_version_wheel = _write_wheel(
        source_dir / "wrong-version-wheel" / "cachet_kv-999.0.0-py3-none-any.whl",
        metadata_version="999.0.0",
        dist_info_prefix="cachet_kv-999.0.0.dist-info",
    )
    with pytest.raises(ValueError, match="current project version"):
        build_release_bundle(
            **{**release_kwargs, "package_wheel": wrong_version_wheel},
            output_dir=tmp_path / "strict-wrong-wheel-version-bundle",
            require_complete_v1=True,
        )

    bundle = build_release_bundle(
        **release_kwargs,
        output_dir=bundle_dir,
        require_complete_v1=True,
    )
    record = release_bundle_to_record(bundle)

    assert record["ok"] is True
    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "sglang_live_v1_benchmark",
        "storage_benchmark",
        "benchmark_evidence_gate",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "engine_launch_config",
        "engine_launch_config",
        "release_evidence",
        "preflight",
        "plan_execution",
        "databricks_run_status",
        "databricks_run_status",
        "databricks_run_status",
        "databricks_run_status",
        "package_wheel",
        "pr_evidence",
        "dependency_freshness",
        "requirements_matrix",
        "github_governance",
        "repository_hygiene",
        "native_probe_factories",
    ]
    gate_artifact = next(artifact for artifact in record["artifacts"] if artifact["role"] == "benchmark_evidence_gate")
    assert gate_artifact["bundled_path"] == "benchmark_evidence_gate.json"
    assert gate_artifact["record_type"] == BENCHMARK_EVIDENCE_GATE_RECORD_TYPE
    matrix_artifact = next(artifact for artifact in record["artifacts"] if artifact["role"] == "requirements_matrix")
    assert matrix_artifact["bundled_path"] == "v1_requirements_matrix.md"
    assert "record_type" not in matrix_artifact
    assert "# V1 Requirements Matrix" in (bundle_dir / matrix_artifact["bundled_path"]).read_text(encoding="utf-8")
    status_records = [
        json.loads((bundle_dir / artifact["bundled_path"]).read_text(encoding="utf-8"))["summary"]
        for artifact in record["artifacts"]
        if artifact["role"] == "databricks_run_status"
    ]
    purposes = {
        task["purpose"]
        for status in status_records
        for task in status["submit_payload"]["tasks"]
    }
    assert purposes == {purpose for purpose, _label in STRICT_V1_RELEASE_REQUIRED_DATABRICKS_PURPOSES}
    launch_config_artifacts = [
        artifact for artifact in record["artifacts"] if artifact["role"] == "engine_launch_config"
    ]
    assert [artifact["backend"] for artifact in launch_config_artifacts] == ["vllm", "sglang"]
    assert [artifact["bundled_path"] for artifact in launch_config_artifacts] == [
        "engine_launch_config_09_vllm.json",
        "engine_launch_config_10_sglang.json",
    ]


def test_build_release_bundle_strict_v1_requires_compatibility_status_for_compatibility_benchmark(
    tmp_path,
):
    source_dir = tmp_path / "sources"
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir)
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)
    compatibility_benchmark = _write_json(
        source_dir / "g5-v1-benchmark.json",
        _v1_record(ok=True, hardware_target="aws-g5-a10g"),
    )
    compatibility_status = _write_json(
        source_dir / "g5-run-status.json",
        _databricks_run_status_cli_record(
            succeeded=True,
            purpose=DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
            run_name="cachet-g5-compatibility",
            task_key=DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY,
            node_type_id="g5.8xlarge",
        ),
    )

    with pytest.raises(
        ValueError,
        match="compatibility Databricks run-status evidence for hardware_target 'aws-g5-a10g'",
    ):
        build_release_bundle(
            **{**release_kwargs, "compatibility_benchmark_jsons": (compatibility_benchmark,)},
            output_dir=tmp_path / "strict-missing-compatibility-status",
            require_complete_v1=True,
        )

    bundle = build_release_bundle(
        **{
            **release_kwargs,
            "compatibility_benchmark_jsons": (compatibility_benchmark,),
            "compatibility_databricks_run_status_jsons": (compatibility_status,),
        },
        output_dir=tmp_path / "strict-complete-with-compatibility-status",
        require_complete_v1=True,
    )
    record = release_bundle_to_record(bundle)

    assert record["ok"] is True
    assert record["artifact_count"] == 26
    assert any(artifact["role"] == "compatibility_benchmark" for artifact in record["artifacts"])
    assert any(artifact["role"] == "compatibility_databricks_run_status" for artifact in record["artifacts"])


def test_build_release_bundle_strict_v1_requires_the_benchmark_evidence_gate(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    ungated = _write_release_ready_artifacts(source_dir / "ungated")

    with pytest.raises(ValueError, match="Strict V1 release bundle requires benchmark evidence gate sidecar$"):
        build_release_bundle(
            **{
                **release_kwargs,
                "v1_benchmark_json": ungated["v1"],
                "storage_benchmark_json": ungated["storage"],
                "benchmark_evidence_gate_json": None,
                "engine_probe_jsons": (ungated["vllm"], ungated["sglang"]),
                "engine_actions_jsons": (ungated["vllm_actions"], ungated["sglang_actions"]),
                "release_evidence_json": ungated["evidence"],
                "preflight_json": ungated["preflight"],
            },
            output_dir=tmp_path / "strict-missing-benchmark-evidence-gate",
            require_complete_v1=True,
        )


def test_build_release_bundle_revalidates_the_bundled_benchmark_evidence_gate(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    gate = json.loads(release_kwargs["benchmark_evidence_gate_json"].read_text(encoding="utf-8"))
    tampered_gate = _write_json(
        source_dir / "tampered-benchmark-gate.json",
        {**gate, "checked_cache_requests": gate["checked_cache_requests"] + 1},
    )
    tampered_inputs = {
        "v1_benchmark_json": release_kwargs["v1_benchmark_json"],
        "storage_benchmark_json": release_kwargs["storage_benchmark_json"],
        "engine_probe_jsons": release_kwargs["engine_probe_jsons"],
        "engine_actions_jsons": release_kwargs["engine_actions_jsons"],
        "benchmark_evidence_gate_json": tampered_gate,
    }
    tampered_evidence = release_evidence_to_record(evaluate_release_evidence_files(**tampered_inputs))
    forged_evidence = _write_json(
        source_dir / "forged-release-evidence.json",
        {**tampered_evidence, "ok": True, "issues": [], "benchmark_evidence_gate_ok": True},
    )
    tampered_preflight = source_dir / "tampered-release-inputs.json"
    write_release_evidence_input_status_json(
        inspect_release_evidence_input_files(**tampered_inputs),
        tampered_preflight,
    )
    understated_evidence = _write_json(
        source_dir / "understated-release-evidence.json",
        {
            **json.loads(release_kwargs["release_evidence_json"].read_text(encoding="utf-8")),
            "benchmark_evidence_gate_ok": False,
        },
    )

    assert tampered_evidence["benchmark_evidence_gate_ok"] is False
    with pytest.raises(ValueError, match="benchmark evidence gate must match the v1 benchmark evidence_gate"):
        build_release_bundle(
            **{
                **release_kwargs,
                "benchmark_evidence_gate_json": tampered_gate,
                "release_evidence_json": forged_evidence,
                "preflight_json": tampered_preflight,
            },
            output_dir=tmp_path / "strict-tampered-benchmark-evidence-gate",
            require_complete_v1=True,
        )
    with pytest.raises(ValueError, match="release evidence sidecar benchmark_evidence_gate_ok must be true"):
        build_release_bundle(
            **{**release_kwargs, "release_evidence_json": understated_evidence},
            output_dir=tmp_path / "strict-understated-benchmark-evidence-gate",
            require_complete_v1=True,
        )


def test_release_bundle_cli_bundles_the_benchmark_evidence_gate(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources", benchmark_evidence_gate=True)
    output_json = tmp_path / "bundle-record.json"

    exit_code = public_release_bundle.main(
        [
            "--v1-benchmark-json",
            str(artifacts["v1"]),
            "--storage-benchmark-json",
            str(artifacts["storage"]),
            "--benchmark-evidence-gate-json",
            str(artifacts["gate"]),
            "--engine-probe-json",
            str(artifacts["vllm"]),
            "--engine-probe-json",
            str(artifacts["sglang"]),
            "--engine-actions-json",
            str(artifacts["vllm_actions"]),
            "--engine-actions-json",
            str(artifacts["sglang_actions"]),
            "--release-evidence-json",
            str(artifacts["evidence"]),
            "--preflight-json",
            str(artifacts["preflight"]),
            "--output-dir",
            str(tmp_path / "bundle"),
            "--output-json",
            str(output_json),
        ]
    )
    record = json.loads(output_json.read_text(encoding="utf-8"))

    assert exit_code == 0
    assert [artifact["role"] for artifact in record["artifacts"]] == [
        "v1_benchmark",
        "storage_benchmark",
        "benchmark_evidence_gate",
        "engine_probe",
        "engine_probe",
        "engine_connector_actions",
        "engine_connector_actions",
        "release_evidence",
        "preflight",
    ]


def test_build_release_bundle_strict_v1_rejects_databricks_hardware_target_mismatch(tmp_path):
    source_dir = tmp_path / "sources"
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir, node_type_id="g5.4xlarge")
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **release_kwargs,
            output_dir=tmp_path / "strict-wrong-databricks-target",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "hardware_target 'aws-g6-l4'" in error
    assert "g5.4xlarge" not in error


def test_build_release_bundle_strict_v1_rejects_non_default_g6_node_type(tmp_path):
    source_dir = tmp_path / "sources"
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir, node_type_id="g6.4xlarge")
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **release_kwargs,
            output_dir=tmp_path / "strict-wrong-g6-node-type",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "node_type_id 'g6.8xlarge'" in error
    assert "g6.4xlarge" not in error


def test_build_release_bundle_strict_v1_requires_default_g6_release_target(tmp_path):
    source_dir = tmp_path / "sources"
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir, node_type_id="g5.8xlarge")
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=run_statuses,
        hardware_target="aws-g5-a10g",
    )

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **release_kwargs,
            output_dir=tmp_path / "strict-g5-release-target",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "v1 benchmark hardware_target must be the strict V1 release target 'aws-g6-l4'" in error
    assert "benchmark plan execution sidecar plan_source.hardware_target must match strict V1 release target 'aws-g6-l4'" in error
    assert "g5.8xlarge" not in error


def test_build_release_bundle_strict_v1_accepts_matching_non_default_plan_source_suite_id(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir)
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=run_statuses,
        suite_id="v1-release-suite-2026-06-21",
    )

    bundle = build_release_bundle(
        **release_kwargs,
        output_dir=bundle_dir,
        require_complete_v1=True,
    )
    record = release_bundle_to_record(bundle)

    assert record["ok"] is True
    plan_artifact = next(artifact for artifact in record["artifacts"] if artifact["role"] == "plan_execution")
    plan_record = json.loads((bundle_dir / plan_artifact["bundled_path"]).read_text(encoding="utf-8"))
    v1_artifact = next(artifact for artifact in record["artifacts"] if artifact["role"] == "v1_benchmark")
    v1_record = json.loads((bundle_dir / v1_artifact["bundled_path"]).read_text(encoding="utf-8"))
    assert plan_record["plan_source"]["suite_id"] == "v1-release-suite-2026-06-21"
    assert plan_record["plan_source"]["suite_id"] == v1_record["suite"]["suite_id"]


def test_build_release_bundle_strict_v1_requires_requirements_matrix(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )

    with pytest.raises(ValueError, match="V1 requirements matrix"):
        build_release_bundle(
            **{**release_kwargs, "requirements_matrix_md": None},
            output_dir=tmp_path / "strict-missing-requirements-matrix",
            require_complete_v1=True,
        )


def test_build_release_bundle_strict_v1_requires_dependency_freshness(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )

    with pytest.raises(ValueError, match="dependency freshness sidecar"):
        build_release_bundle(
            **{**release_kwargs, "dependency_freshness_json": None},
            output_dir=tmp_path / "strict-missing-dependency-freshness",
            require_complete_v1=True,
        )


def test_build_release_bundle_strict_v1_rejects_wrong_plan_source_target(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    wrong_target_record = _plan_execution_record(ok=True)
    wrong_target_record["plan_source"]["plan_version"] = "v0"
    wrong_target_record["plan_source"]["model_id"] = "qwen2:7b"
    wrong_target_record["plan_source"]["hardware_target"] = "aws-g6"
    wrong_target_record["plan_source"]["suite_id"] = ""
    wrong_target_record["plan_source"].pop("command_count")
    wrong_target_plan = _write_json(source_dir / "wrong-target-plan-execution.json", wrong_target_record)

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **{**release_kwargs, "plan_execution_jsons": (wrong_target_plan,)},
            output_dir=tmp_path / "strict-wrong-plan-source-target",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "benchmark plan execution sidecar plan_source.plan_version must be 'v1'" in error
    assert "benchmark plan execution sidecar plan_source.model_id must be 'qwen3:4b-instruct'" in error
    assert "benchmark plan execution sidecar plan_source.hardware_target must be one of" in error
    assert "benchmark plan execution sidecar plan_source.hardware_target must match strict V1 release target" in error
    assert "benchmark plan execution sidecar plan_source.suite_id must be a non-empty string" in error
    assert "benchmark plan execution sidecar plan_source.command_count must be a positive integer" in error


def test_build_release_bundle_strict_v1_requires_matching_plan_source_suite_id(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    wrong_suite_record = _plan_execution_record(ok=True)
    wrong_suite_record["plan_source"]["suite_id"] = "other-suite"
    wrong_suite_plan = _write_json(source_dir / "wrong-suite-plan-execution.json", wrong_suite_record)

    with pytest.raises(ValueError, match=r"plan_source\.suite_id must match V1 benchmark suite_id 'v1-suite'"):
        build_release_bundle(
            **{**release_kwargs, "plan_execution_jsons": (wrong_suite_plan,)},
            output_dir=tmp_path / "strict-wrong-plan-source-suite",
            require_complete_v1=True,
        )


def test_build_release_bundle_strict_v1_requires_handoff_generation_plan_source(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    missing_handoff_record = _plan_execution_record(ok=True)
    missing_handoff_record["plan_source"]["benchmark_handoff_generation_datasets"] = [
        "biography",
        "hotpotqa",
    ]
    missing_handoff_record["plan_source"].pop("benchmark_handoff_enrichment_datasets")
    missing_handoff_plan = _write_json(source_dir / "missing-handoff-plan-execution.json", missing_handoff_record)

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **{**release_kwargs, "plan_execution_jsons": (missing_handoff_plan,)},
            output_dir=tmp_path / "strict-missing-handoff-plan-source",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "plan_source.benchmark_handoff_generation_datasets must generate handoff bundles" in error
    assert "plan_source.benchmark_handoff_enrichment_datasets must enrich handoff JSONL" in error


def test_build_release_bundle_rejects_malformed_requirements_matrix(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    bad_matrix = _write_text(
        source_dir / "bad-requirements-matrix.md",
        "# V1 Requirements Matrix\n\nOnly a title is not enough.\n",
    )

    with pytest.raises(ValueError, match="requirements matrix artifact must include"):
        build_release_bundle(
            **{**release_kwargs, "requirements_matrix_md": bad_matrix},
            output_dir=tmp_path / "strict-bad-requirements-matrix",
            require_complete_v1=True,
        )


def test_build_release_bundle_rejects_requirements_matrix_missing_strict_artifact_label(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    missing_label = "vLLM/SGLang engine launch config sidecars"
    assert any(label == missing_label for _role, _count, label in STRICT_V1_RELEASE_REQUIRED_ARTIFACTS)
    bad_matrix_text = re.sub(
        r"vLLM/SGLang engine launch config\s+sidecars",
        "tested package artifact",
        (REPO_ROOT / "docs" / "v1-requirements-matrix.md").read_text(encoding="utf-8"),
    )
    bad_matrix = _write_text(source_dir / "stale-requirements-matrix.md", bad_matrix_text)

    with pytest.raises(ValueError, match=missing_label):
        build_release_bundle(
            **{**release_kwargs, "requirements_matrix_md": bad_matrix},
            output_dir=tmp_path / "strict-stale-requirements-matrix",
            require_complete_v1=True,
        )


@pytest.mark.parametrize("engine_probe_jsons", ((), ("vllm",)))
def test_build_release_bundle_strict_v1_requires_native_engine_probe_sidecars(tmp_path, engine_probe_jsons):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    selected_probes = tuple(
        path for path in release_kwargs["engine_probe_jsons"] if path.stem.startswith(engine_probe_jsons)
    )

    with pytest.raises(ValueError, match=r"vLLM/SGLang native engine probe sidecars"):
        build_release_bundle(
            **{**release_kwargs, "engine_probe_jsons": selected_probes},
            output_dir=tmp_path / f"strict-missing-probes-{len(selected_probes)}",
            require_complete_v1=True,
        )


@pytest.mark.parametrize("engine_actions_jsons", ((), ("vllm_actions",)))
def test_build_release_bundle_strict_v1_requires_connector_action_sidecars(tmp_path, engine_actions_jsons):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    selected_actions = ()
    if engine_actions_jsons:
        selected_actions = tuple(
            path
            for path in release_kwargs["engine_actions_jsons"]
            if any(action_key in path.name.replace("-", "_") for action_key in engine_actions_jsons)
        )

    with pytest.raises(ValueError, match="vLLM/SGLang connector action sidecars"):
        build_release_bundle(
            **{**release_kwargs, "engine_actions_jsons": selected_actions},
            output_dir=tmp_path / f"strict-missing-actions-{len(selected_actions)}",
            require_complete_v1=True,
        )


def test_build_release_bundle_strict_v1_requires_engine_launch_config_sidecars(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )

    with pytest.raises(ValueError, match="vLLM/SGLang engine launch config sidecars"):
        build_release_bundle(
            **{**release_kwargs, "engine_launch_config_jsons": ()},
            output_dir=tmp_path / "strict-missing-launch-configs",
            require_complete_v1=True,
        )

    with pytest.raises(ValueError, match="missing engine launch config backends: sglang"):
        build_release_bundle(
            **{
                **release_kwargs,
                "engine_launch_config_jsons": (
                    release_kwargs["engine_launch_config_jsons"][0],
                    release_kwargs["engine_launch_config_jsons"][0],
                ),
            },
            output_dir=tmp_path / "strict-duplicate-launch-config-backend",
            require_complete_v1=True,
        )


def test_build_release_bundle_rejects_invalid_engine_launch_config(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    invalid_launch_config = _write_json(
        source_dir / "invalid-launch-config.json",
        {"kv_connector": "MissingDocumentKVExtraConfig"},
    )

    with pytest.raises(ValueError, match="engine launch config must match either"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_launch_config_jsons=(invalid_launch_config,),
            output_dir=tmp_path / "invalid-launch-config-bundle",
        )


@pytest.mark.parametrize(
    ("unsupported_backend", "expected_label"),
    STRICT_V1_RELEASE_REQUIRED_NATIVE_PROBE_FACTORY_SUPPORT,
)
def test_build_release_bundle_strict_v1_requires_supported_native_probe_factories(
    tmp_path,
    unsupported_backend,
    expected_label,
):
    source_dir = tmp_path / unsupported_backend
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    unsupported_record = _native_probe_factories_record(supported=True)
    for factory in unsupported_record["factories"]:
        if factory["backend"] == unsupported_backend:
            factory["supported"] = False
            factory["reason"] = f"{unsupported_backend} native probe factory is not available"
    unsupported_native_probe_factories = _write_json(
        source_dir / f"unsupported-{unsupported_backend}-native-probe-factories.json",
        unsupported_record,
    )

    with pytest.raises(ValueError, match=expected_label):
        build_release_bundle(
            **{**release_kwargs, "native_probe_factories_jsons": (unsupported_native_probe_factories,)},
            output_dir=tmp_path / f"strict-unsupported-{unsupported_backend}",
            require_complete_v1=True,
        )


@pytest.mark.parametrize("contract_kind", ("adapter", "runtime"))
def test_build_release_bundle_rejects_native_probe_support_without_delegate_contract_proof(tmp_path, contract_kind):
    source_dir = tmp_path / f"{contract_kind}-contractless-native-factories"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    contractless_record = _native_probe_factories_record(supported=True)
    for factory in contractless_record["factories"]:
        del factory[f"delegate_{contract_kind}_contract"]
        del factory[f"delegate_{contract_kind}_contract_valid"]
    contractless_native_probe_factories = _write_json(
        source_dir / f"{contract_kind}-contractless-native-probe-factories.json",
        contractless_record,
    )

    with pytest.raises(ValueError, match=rf"delegate_{contract_kind}_contract_valid must be boolean"):
        build_release_bundle(
            **{**release_kwargs, "native_probe_factories_jsons": (contractless_native_probe_factories,)},
            output_dir=tmp_path / f"strict-{contract_kind}-contractless-native-factories",
            require_complete_v1=True,
        )


def test_build_release_bundle_strict_v1_accepts_split_native_probe_factory_support(tmp_path):
    source_dir = tmp_path / "sources"
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=_strict_v1_databricks_run_status_paths(source_dir),
    )
    vllm_only_record = _native_probe_factories_record(supported=True)
    sglang_only_record = _native_probe_factories_record(supported=True)
    for factory in vllm_only_record["factories"]:
        if factory["backend"] == "sglang":
            factory["supported"] = False
            factory["reason"] = "sglang native probe factory is not available"
    for factory in sglang_only_record["factories"]:
        if factory["backend"] == "vllm":
            factory["supported"] = False
            factory["reason"] = "vllm native probe factory is not available"
    vllm_only_path = _write_json(source_dir / "vllm-only-native-probe-factories.json", vllm_only_record)
    sglang_only_path = _write_json(source_dir / "sglang-only-native-probe-factories.json", sglang_only_record)

    bundle = build_release_bundle(
        **{**release_kwargs, "native_probe_factories_jsons": (vllm_only_path, sglang_only_path)},
        output_dir=tmp_path / "strict-split-native-support",
        require_complete_v1=True,
    )

    assert release_bundle_to_record(bundle)["ok"] is True


@pytest.mark.parametrize(("omitted_purpose", "expected_label"), STRICT_V1_RELEASE_REQUIRED_DATABRICKS_PURPOSES)
def test_build_release_bundle_strict_v1_reports_each_missing_databricks_purpose(
    tmp_path,
    omitted_purpose,
    expected_label,
):
    source_dir = tmp_path / omitted_purpose
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir, omit_purpose=omitted_purpose)
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)

    with pytest.raises(ValueError, match=expected_label):
        build_release_bundle(
            **release_kwargs,
            output_dir=tmp_path / f"strict-missing-{omitted_purpose}",
            require_complete_v1=True,
        )


def test_build_release_bundle_strict_v1_rejects_duplicate_databricks_purpose_evidence(tmp_path):
    source_dir = tmp_path / "sources"
    purpose, run_name, task_key, _ = STRICT_V1_DATABRICKS_RUN_STATUS_CASES[0]
    duplicate_status = _write_json(
        source_dir / "databricks-run-status-v1-stale.json",
        _strict_v1_databricks_run_status_record(
            purpose=purpose,
            run_name=f"{run_name}-stale",
            task_key=task_key,
            wrapped=True,
        ),
    )
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir) + (duplicate_status,)
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **release_kwargs,
            output_dir=tmp_path / "strict-duplicate-databricks-purpose",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "V1 benchmark Databricks run-status evidence must appear exactly once" in error
    assert "databricks-run-status-v1.json#document_kv_vllm_smoke" in error
    assert "databricks-run-status-v1-stale.json#document_kv_vllm_smoke" in error


def test_build_release_bundle_strict_v1_rejects_databricks_purpose_identity_mismatch(tmp_path):
    source_dir = tmp_path / "sources"
    mismatched_purpose, _run_name, expected_task_key, mismatched_suffix = STRICT_V1_DATABRICKS_RUN_STATUS_CASES[1]
    run_statuses = tuple(
        _write_json(
            source_dir / f"databricks-run-status-{suffix}.json",
            _strict_v1_databricks_run_status_record(
                purpose=purpose,
                run_name=run_name,
                task_key=f"{task_key}_stale" if purpose == mismatched_purpose else task_key,
                wrapped=True,
            ),
        )
        for purpose, run_name, task_key, suffix in STRICT_V1_DATABRICKS_RUN_STATUS_CASES
    )
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **release_kwargs,
            output_dir=tmp_path / "strict-mismatched-databricks-identity",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "storage-reader benchmark Databricks run-status evidence must use task_key" in error
    assert f"task_key {expected_task_key!r}" in error
    assert f"databricks-run-status-{mismatched_suffix}.json#document_kv_storage_benchmark_stale" in error


def test_build_release_bundle_strict_v1_rejects_combined_databricks_purpose_sidecar(tmp_path):
    source_dir = tmp_path / "sources"
    source_records = [
        _strict_v1_databricks_run_status_record(
            purpose=purpose,
            run_name=run_name,
            task_key=task_key,
            wrapped=False,
        )
        for purpose, run_name, task_key, _ in STRICT_V1_DATABRICKS_RUN_STATUS_CASES
    ]
    combined_record = json.loads(json.dumps(source_records[0]))
    combined_record["run_name"] = "cachet-combined-target-run"
    combined_record["tasks"] = [task for record in source_records for task in record["tasks"]]
    combined_record["task_count"] = len(combined_record["tasks"])
    combined_record["submit_payload"]["run_name"] = "cachet-combined-target-run"
    combined_record["submit_payload"]["tasks"] = [
        task for record in source_records for task in record["submit_payload"]["tasks"]
    ]
    combined_record["submit_payload"]["task_count"] = len(combined_record["submit_payload"]["tasks"])
    combined_record["submit_payload"]["task_keys"] = [
        task["task_key"] for task in combined_record["submit_payload"]["tasks"]
    ]
    combined_status = _write_json(
        source_dir / "databricks-run-status-combined.json",
        {"ok": True, "action": "get", "summary": combined_record},
    )
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=(combined_status,),
    )

    with pytest.raises(ValueError) as exc_info:
        build_release_bundle(
            **release_kwargs,
            output_dir=tmp_path / "strict-combined-databricks-purpose",
            require_complete_v1=True,
        )

    error = str(exc_info.value)
    assert "databricks-run-status-combined.json must not mix strict V1 purposes" in error
    assert "4 occurrences" in error


def test_build_release_bundle_strict_v1_accepts_matrix_engine_probe_status_sidecar(tmp_path):
    source_dir = tmp_path / "sources"
    benchmark_status, storage_status, vllm_engine_status, sglang_engine_status = (
        _strict_v1_databricks_run_status_paths(source_dir)
    )
    vllm_record = json.loads(vllm_engine_status.read_text(encoding="utf-8"))["summary"]
    sglang_record = json.loads(sglang_engine_status.read_text(encoding="utf-8"))["summary"]
    matrix_record = json.loads(json.dumps(vllm_record))
    matrix_record["run_name"] = "cachet-native-engine-probe-matrix"
    matrix_record["tasks"] = [vllm_record["tasks"][0], sglang_record["tasks"][0]]
    matrix_record["task_count"] = len(matrix_record["tasks"])
    matrix_record["submit_payload"]["run_name"] = "cachet-native-engine-probe-matrix"
    matrix_record["submit_payload"]["tasks"] = [
        vllm_record["submit_payload"]["tasks"][0],
        sglang_record["submit_payload"]["tasks"][0],
    ]
    matrix_record["submit_payload"]["task_count"] = len(matrix_record["submit_payload"]["tasks"])
    matrix_record["submit_payload"]["task_keys"] = [
        task["task_key"] for task in matrix_record["submit_payload"]["tasks"]
    ]
    matrix_status = _write_json(
        source_dir / "databricks-run-status-engine-probe-matrix.json",
        {"ok": True, "action": "get", "summary": matrix_record},
    )
    release_kwargs = _strict_v1_release_bundle_kwargs(
        source_dir,
        databricks_run_status_jsons=(benchmark_status, storage_status, matrix_status),
    )

    bundle = build_release_bundle(
        **release_kwargs,
        output_dir=tmp_path / "strict-matrix-engine-status",
        require_complete_v1=True,
    )

    assert release_bundle_to_record(bundle)["ok"] is True


def test_build_release_bundle_strict_v1_accepts_direct_databricks_status_records(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    run_statuses = _strict_v1_databricks_run_status_paths(source_dir, wrapped=False)
    release_kwargs = _strict_v1_release_bundle_kwargs(source_dir, databricks_run_status_jsons=run_statuses)

    bundle = build_release_bundle(
        **release_kwargs,
        output_dir=bundle_dir,
        require_complete_v1=True,
    )
    record = release_bundle_to_record(bundle)

    assert record["ok"] is True
    bundled_statuses = [
        json.loads((bundle_dir / artifact["bundled_path"]).read_text(encoding="utf-8"))
        for artifact in record["artifacts"]
        if artifact["role"] == "databricks_run_status"
    ]
    assert {status["record_type"] for status in bundled_statuses} == {DATABRICKS_RUN_STATUS_RECORD_TYPE}


def test_build_release_bundle_can_include_native_probe_factories(tmp_path):
    source_dir = tmp_path / "sources"
    bundle_dir = tmp_path / "bundle"
    artifacts = _write_release_ready_artifacts(source_dir)
    native_probe_factories = _write_json(
        source_dir / "native-probe-factories.json",
        _native_probe_factories_record(),
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        native_probe_factories_jsons=(native_probe_factories,),
        output_dir=bundle_dir,
    )
    record = release_bundle_to_record(bundle)

    assert record["artifacts"][-1]["role"] == "native_probe_factories"
    assert record["artifacts"][-1]["record_type"] == NATIVE_PROBE_FACTORIES_RECORD_TYPE
    assert record["artifacts"][-1]["bundled_path"] == "native_probe_factories_07.json"
    bundled_record = json.loads((bundle_dir / "native_probe_factories_07.json").read_text(encoding="utf-8"))
    assert bundled_record["record_type"] == NATIVE_PROBE_FACTORIES_RECORD_TYPE
    assert {factory["backend"] for factory in bundled_record["factories"]} == {"vllm", "sglang"}


def test_build_release_bundle_rejects_invalid_native_probe_factories(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    invalid_record = _native_probe_factories_record()
    invalid_record["factories"] = invalid_record["factories"][:1]
    invalid_native_probe_factories = _write_json(tmp_path / "invalid-native-probe-factories.json", invalid_record)

    with pytest.raises(ValueError, match="native probe factories sidecar backends must match required backends"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            native_probe_factories_jsons=(invalid_native_probe_factories,),
            output_dir=tmp_path / "invalid-native-probe-factories-bundle",
        )

    wrong_path_record = _native_probe_factories_record()
    wrong_path_record["factories"][0]["factory_path"] = "downstream:factory"
    wrong_path_native_probe_factories = _write_json(
        tmp_path / "wrong-path-native-probe-factories.json",
        wrong_path_record,
    )
    with pytest.raises(ValueError, match="factory_path must match the built-in vllm factory path"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            native_probe_factories_jsons=(wrong_path_native_probe_factories,),
            output_dir=tmp_path / "wrong-path-native-probe-factories-bundle",
        )

    wrong_profile_record = _native_probe_factories_record()
    del wrong_profile_record["factories"][0]["serving_environment_profile"]["dependency_constraints"]
    wrong_profile_native_probe_factories = _write_json(
        tmp_path / "wrong-profile-native-probe-factories.json",
        wrong_profile_record,
    )
    with pytest.raises(ValueError, match="serving_environment_profile must match the built-in vllm profile"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            native_probe_factories_jsons=(wrong_profile_native_probe_factories,),
            output_dir=tmp_path / "wrong-profile-native-probe-factories-bundle",
        )

    wrong_contract_record = _native_probe_factories_record()
    wrong_contract_record["factories"][0]["adapter_contract"]["requires_native_probe"] = False
    wrong_contract_native_probe_factories = _write_json(
        tmp_path / "wrong-contract-native-probe-factories.json",
        wrong_contract_record,
    )
    with pytest.raises(ValueError, match=r"adapter_contract\.requires_native_probe must match"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            native_probe_factories_jsons=(wrong_contract_native_probe_factories,),
            output_dir=tmp_path / "wrong-contract-native-probe-factories-bundle",
        )

    inconsistent_supported_record = _native_probe_factories_record(supported=True)
    inconsistent_supported_record["factories"][0]["package_importable"] = False
    inconsistent_supported_native_probe_factories = _write_json(
        tmp_path / "inconsistent-supported-native-probe-factories.json",
        inconsistent_supported_record,
    )
    with pytest.raises(ValueError, match="package_importable must be true when supported is true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            native_probe_factories_jsons=(inconsistent_supported_native_probe_factories,),
            output_dir=tmp_path / "inconsistent-supported-native-probe-factories-bundle",
        )


def test_build_release_bundle_rejects_invalid_package_wheel_pr_evidence_or_github_governance(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    bad_wheel = tmp_path / "not-a-wheel.txt"
    bad_wheel.write_bytes(b"not a wheel")
    failed_pr_evidence = _write_json(tmp_path / "failed-pr-evidence.json", _pr_evidence_record(ok=False))
    failed_github_governance = _write_json(
        tmp_path / "failed-github-governance.json",
        _github_governance_cli_record(ok=False),
    )
    internal_github_governance_record = _github_governance_cli_record(ok=True)
    internal_github_governance_record["summary"]["visibility"] = "internal"
    internal_github_governance = _write_json(
        tmp_path / "internal-github-governance.json",
        internal_github_governance_record,
    )
    raw_response_github_governance = _write_json(
        tmp_path / "raw-response-github-governance.json",
        {
            **_github_governance_cli_record(ok=True),
            "response": {"headers": {"authorization": "do-not-bundle-me"}},
        },
    )
    raw_summary_github_governance_record = _github_governance_cli_record(ok=True)
    raw_summary_github_governance_record["summary"]["response"] = {
        "headers": {"authorization": "do-not-bundle-me"}
    }
    raw_summary_github_governance = _write_json(
        tmp_path / "raw-summary-github-governance.json",
        raw_summary_github_governance_record,
    )
    raw_allowed_summary_field_github_governance_record = _github_governance_cli_record(ok=True)
    raw_allowed_summary_field_github_governance_record["summary"]["description"] = {
        "raw": {"authorization": "do-not-bundle-me"}
    }
    raw_allowed_summary_field_github_governance = _write_json(
        tmp_path / "raw-allowed-summary-field-github-governance.json",
        raw_allowed_summary_field_github_governance_record,
    )
    unbranded_github_governance_record = _github_governance_cli_record(ok=True)
    unbranded_github_governance_record["summary"]["description"] = "Document KV-cache orchestration."
    unbranded_github_governance_record["summary"]["topics"] = ["long-context"]
    unbranded_github_governance = _write_json(
        tmp_path / "unbranded-github-governance.json",
        unbranded_github_governance_record,
    )
    missing_topic_github_governance_record = _github_governance_cli_record(ok=True)
    missing_topic_github_governance_record["summary"]["topics"] = ["cachet"]
    missing_topic_github_governance = _write_json(
        tmp_path / "missing-topic-github-governance.json",
        missing_topic_github_governance_record,
    )
    stale_repository_github_governance_record = _github_governance_cli_record(ok=True)
    stale_repository_github_governance_record["summary"]["repository"] = "owner/cachet-kv"
    stale_repository_github_governance = _write_json(
        tmp_path / "stale-repository-github-governance.json",
        stale_repository_github_governance_record,
    )
    stale_homepage_github_governance_record = _github_governance_cli_record(ok=True)
    stale_homepage_github_governance_record["summary"]["homepage"] = (
        "https://github.com/owner/document-kv"
    )
    stale_homepage_github_governance = _write_json(
        tmp_path / "stale-homepage-github-governance.json",
        stale_homepage_github_governance_record,
    )
    raw_branch_protection_github_governance_record = _github_governance_cli_record(ok=True)
    raw_branch_protection_github_governance_record["summary"]["branch_protection"]["raw"] = {
        "headers": {"authorization": "do-not-bundle-me"}
    }
    raw_branch_protection_github_governance = _write_json(
        tmp_path / "raw-branch-protection-github-governance.json",
        raw_branch_protection_github_governance_record,
    )
    raw_status_checks_github_governance_record = _github_governance_cli_record(ok=True)
    raw_status_checks_github_governance_record["summary"]["branch_protection"]["required_status_checks"][
        "checks"
    ] = [{"context": "Test and build", "app": {"slug": "do-not-bundle-me"}}]
    raw_status_checks_github_governance = _write_json(
        tmp_path / "raw-status-checks-github-governance.json",
        raw_status_checks_github_governance_record,
    )
    raw_pr_reviews_github_governance_record = _github_governance_cli_record(ok=True)
    raw_pr_reviews_github_governance_record["summary"]["branch_protection"]["required_pull_request_reviews"][
        "bypass_pull_request_allowances"
    ] = {"users": [{"login": "do-not-bundle-me"}]}
    raw_pr_reviews_github_governance = _write_json(
        tmp_path / "raw-pr-reviews-github-governance.json",
        raw_pr_reviews_github_governance_record,
    )
    missing_merge_settings_github_governance_record = _github_governance_cli_record(ok=True)
    missing_merge_settings_github_governance_record["summary"].pop("merge_settings")
    missing_merge_settings_github_governance = _write_json(
        tmp_path / "missing-merge-settings-github-governance.json",
        missing_merge_settings_github_governance_record,
    )
    raw_merge_settings_github_governance_record = _github_governance_cli_record(ok=True)
    raw_merge_settings_github_governance_record["summary"]["merge_settings"]["raw"] = {
        "headers": {"authorization": "do-not-bundle-me"}
    }
    raw_merge_settings_github_governance = _write_json(
        tmp_path / "raw-merge-settings-github-governance.json",
        raw_merge_settings_github_governance_record,
    )
    object_merge_settings_github_governance_record = _github_governance_cli_record(ok=True)
    object_merge_settings_github_governance_record["summary"]["merge_settings"]["allow_merge_commit"] = {
        "enabled": False
    }
    object_merge_settings_github_governance = _write_json(
        tmp_path / "object-merge-settings-github-governance.json",
        object_merge_settings_github_governance_record,
    )
    missing_merge_setting_github_governance = {}
    for field_name in (
        "allow_auto_merge",
        "allow_merge_commit",
        "allow_rebase_merge",
        "allow_squash_merge",
        "delete_branch_on_merge",
    ):
        missing_field_record = _github_governance_cli_record(ok=True)
        missing_field_record["summary"]["merge_settings"].pop(field_name)
        missing_merge_setting_github_governance[field_name] = _write_json(
            tmp_path / f"missing-{field_name.replace('_', '-')}-github-governance.json",
            missing_field_record,
        )
    raw_contexts_github_governance_record = _github_governance_cli_record(ok=True)
    raw_contexts_github_governance_record["summary"]["branch_protection"]["required_status_checks"]["contexts"] = [
        "Test and build",
        {"context": "do-not-bundle-me"},
    ]
    raw_contexts_github_governance = _write_json(
        tmp_path / "raw-contexts-github-governance.json",
        raw_contexts_github_governance_record,
    )
    unexpected_open_pr_github_governance_record = _github_governance_cli_record(ok=True)
    unexpected_open_pr_github_governance_record["summary"]["ok"] = False
    unexpected_open_pr_github_governance_record["summary"]["open_pull_requests"]["total_count"] = 1
    unexpected_open_pr_github_governance_record["summary"]["open_pull_requests"]["unexpected_count"] = 1
    unexpected_open_pr_github_governance_record["summary"]["open_pull_requests"]["unexpected"] = [
        {
            "number": 72,
            "title": "Stale experiment branch",
            "draft": True,
            "html_url": "https://github.com/owner/cachet/pull/72",
            "head_ref": "experiment",
            "base_ref": "main",
        }
    ]
    unexpected_open_pr_github_governance_record["summary"]["issues"] = [
        "repository must not have unexpected open pull requests: #72",
    ]
    unexpected_open_pr_github_governance = _write_json(
        tmp_path / "unexpected-open-pr-github-governance.json",
        unexpected_open_pr_github_governance_record,
    )
    truncated_open_pr_github_governance_record = _github_governance_cli_record(ok=True)
    truncated_open_pr_github_governance_record["summary"]["open_pull_requests"]["truncated"] = True
    truncated_open_pr_github_governance = _write_json(
        tmp_path / "truncated-open-pr-github-governance.json",
        truncated_open_pr_github_governance_record,
    )
    admin_bypass_github_governance_record = _github_governance_cli_record(ok=True)
    admin_bypass_github_governance_record["summary"]["branch_protection"]["enforce_admins"] = False
    admin_bypass_github_governance = _write_json(
        tmp_path / "admin-bypass-github-governance.json",
        admin_bypass_github_governance_record,
    )
    unsafe_merge_github_governance_record = _github_governance_cli_record(ok=True)
    unsafe_merge_github_governance_record["summary"]["merge_settings"]["allow_squash_merge"] = False
    unsafe_merge_github_governance_record["summary"]["merge_settings"]["allow_rebase_merge"] = False
    unsafe_merge_github_governance_record["summary"]["merge_settings"]["delete_branch_on_merge"] = False
    unsafe_merge_github_governance = _write_json(
        tmp_path / "unsafe-merge-github-governance.json",
        unsafe_merge_github_governance_record,
    )
    disabled_auto_merge_github_governance_record = _github_governance_cli_record(ok=True)
    disabled_auto_merge_github_governance_record["summary"]["merge_settings"]["allow_auto_merge"] = False
    disabled_auto_merge_github_governance = _write_json(
        tmp_path / "disabled-auto-merge-github-governance.json",
        disabled_auto_merge_github_governance_record,
    )
    raw_open_pr_github_governance_record = _github_governance_cli_record(ok=True)
    raw_open_pr_github_governance_record["summary"]["open_pull_requests"]["response"] = {
        "headers": {"authorization": "do-not-bundle-me"}
    }
    raw_open_pr_github_governance = _write_json(
        tmp_path / "raw-open-pr-github-governance.json",
        raw_open_pr_github_governance_record,
    )
    unresolved_review_pr_evidence_record = _pr_evidence_record(ok=True)
    unresolved_review_pr_evidence_record["review_outcome"] = "findings_resolved"
    unresolved_review_pr_evidence_record["review_findings_resolved"] = False
    unresolved_review_pr_evidence = _write_json(
        tmp_path / "unresolved-review-pr-evidence.json",
        unresolved_review_pr_evidence_record,
    )
    failed_plan_execution = _write_json(tmp_path / "failed-plan-execution.json", _plan_execution_record(ok=False))
    failed_run_status = _write_json(
        tmp_path / "failed-databricks-run-status.json",
        _databricks_run_status_record(succeeded=False),
    )
    raw_response_run_status = _write_json(
        tmp_path / "raw-response-databricks-run-status.json",
        {
            **_databricks_run_status_cli_record(succeeded=True),
            "response": {"tasks": [{"notebook_task": {"base_parameters": {"token": "do-not-bundle-me"}}}]},
        },
    )
    missing_submit_payload_status_record = _databricks_run_status_record(succeeded=True)
    missing_submit_payload_status_record.pop("submit_payload")
    missing_submit_payload_status = _write_json(
        tmp_path / "missing-submit-payload-databricks-run-status.json",
        missing_submit_payload_status_record,
    )
    active_task_key_status_record = _databricks_run_status_record(succeeded=True)
    active_task_key_status_record["active_task_key"] = "run-benchmark"
    active_task_key_status = _write_json(
        tmp_path / "active-taskkey-databricks-run-status.json",
        active_task_key_status_record,
    )
    unsupported_gpu_submit_payload_status_record = _databricks_run_status_record(succeeded=True)
    unsupported_gpu_submit_payload_status_record["submit_payload"]["aws_single_node_gpu_type"] = False
    unsupported_gpu_submit_payload_status_record["submit_payload"]["tasks"][0]["node_type_id"] = "g6.4xlarge"
    unsupported_gpu_submit_payload_status = _write_json(
        tmp_path / "unsupported-gpu-submit-payload-databricks-run-status.json",
        unsupported_gpu_submit_payload_status_record,
    )
    missing_purpose_submit_payload_status_record = _databricks_run_status_record(succeeded=True)
    missing_purpose_submit_payload_status_record["submit_payload"]["tasks"][0]["purpose"] = ""
    missing_purpose_submit_payload_status = _write_json(
        tmp_path / "missing-purpose-submit-payload-databricks-run-status.json",
        missing_purpose_submit_payload_status_record,
    )
    stale_summary_submit_payload_status_record = _databricks_run_status_record(succeeded=True)
    stale_summary_submit_payload_status_record["submit_payload"]["spark_versions"] = [
        "15.3.x-gpu-ml-scala2.12"
    ]
    stale_summary_submit_payload_status = _write_json(
        tmp_path / "stale-summary-submit-payload-databricks-run-status.json",
        stale_summary_submit_payload_status_record,
    )
    empty_tasks_status_record = _databricks_run_status_record(succeeded=True)
    empty_tasks_status_record["task_count"] = 0
    empty_tasks_status_record["tasks"] = []
    empty_tasks_status = _write_json(
        tmp_path / "empty-tasks-databricks-run-status.json",
        empty_tasks_status_record,
    )
    nested_raw_status_record = _databricks_run_status_cli_record(succeeded=True)
    nested_raw_status_record["summary"]["tasks"][0]["notebook_task"] = {
        "base_parameters": {"token": "do-not-bundle-me"}
    }
    nested_raw_status_record["summary"]["submit_payload"]["tasks"][0]["new_cluster"] = {
        "spark_conf": {"spark.secret": "do-not-bundle-me"}
    }
    nested_raw_status = _write_json(
        tmp_path / "nested-raw-databricks-run-status.json",
        nested_raw_status_record,
    )
    raw_object_in_allowed_field_record = _databricks_run_status_cli_record(succeeded=True)
    raw_object_in_allowed_field_record["summary"]["state_message"] = {
        "response": {"token": "do-not-bundle-me"}
    }
    raw_object_in_allowed_field_record["summary"]["tasks"][0]["state_message"] = {
        "notebook_task": {"base_parameters": {"token": "do-not-bundle-me"}}
    }
    raw_object_in_allowed_field_record["summary"]["submit_payload"]["run_name"] = {
        "raw_payload": {"token": "do-not-bundle-me"}
    }
    raw_object_in_allowed_field = _write_json(
        tmp_path / "raw-object-in-allowed-field-databricks-run-status.json",
        raw_object_in_allowed_field_record,
    )
    raw_object_in_wrapper_action_record = _databricks_run_status_cli_record(succeeded=True)
    raw_object_in_wrapper_action_record["action"] = {"response": {"token": "do-not-bundle-me"}}
    raw_object_in_wrapper_action = _write_json(
        tmp_path / "raw-object-in-wrapper-action-databricks-run-status.json",
        raw_object_in_wrapper_action_record,
    )
    failed_repository_hygiene = _write_json(
        tmp_path / "failed-repository-hygiene.json",
        _repository_hygiene_record(ok=False),
    )
    raw_repository_hygiene_record = _repository_hygiene_record(ok=True)
    raw_repository_hygiene_record["raw_status"] = {"tracked": ["do-not-bundle-me"]}
    raw_repository_hygiene = _write_json(
        tmp_path / "raw-repository-hygiene.json",
        raw_repository_hygiene_record,
    )
    stale_policy_repository_hygiene_record = _repository_hygiene_record(ok=True)
    stale_policy_repository_hygiene_record["required_gitignore_patterns"] = [".venv/"]
    stale_policy_repository_hygiene_record["forbidden_tracked_artifact_patterns"] = ["*.tmp"]
    stale_policy_repository_hygiene = _write_json(
        tmp_path / "stale-policy-repository-hygiene.json",
        stale_policy_repository_hygiene_record,
    )
    dirty_repository_hygiene_record = _repository_hygiene_record(ok=True)
    dirty_repository_hygiene_record["dirty_tracked_paths"] = ["src/document_kv_cache/repository_hygiene.py"]
    dirty_repository_hygiene_record["issues"] = ["dirty tracked paths: src/document_kv_cache/repository_hygiene.py"]
    dirty_repository_hygiene = _write_json(
        tmp_path / "dirty-repository-hygiene.json",
        dirty_repository_hygiene_record,
    )
    untracked_repository_hygiene_record = _repository_hygiene_record(ok=True)
    untracked_repository_hygiene_record["forbidden_untracked_paths"] = ["local-output.tmp"]
    untracked_repository_hygiene_record["untracked_path_count"] = 1
    untracked_repository_hygiene_record["issues"] = [
        "forbidden generated or secret-like untracked artifacts: local-output.tmp"
    ]
    untracked_repository_hygiene = _write_json(
        tmp_path / "untracked-repository-hygiene.json",
        untracked_repository_hygiene_record,
    )
    undocumented_repository_hygiene_record = _repository_hygiene_record(ok=True)
    undocumented_repository_hygiene_record["missing_directory_documentation_paths"] = ["src/new_module"]
    undocumented_repository_hygiene_record["issues"] = [
        "directories missing README.md or package docstring: src/new_module"
    ]
    undocumented_repository_hygiene = _write_json(
        tmp_path / "undocumented-repository-hygiene.json",
        undocumented_repository_hygiene_record,
    )

    with pytest.raises(ValueError, match="package wheel artifact source_path"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=bad_wheel,
            output_dir=tmp_path / "bad-wheel-bundle",
        )

    invalid_named_wheel = _write_wheel(tmp_path / "package_wheel.whl")
    with pytest.raises(ValueError, match="valid wheel filename"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=invalid_named_wheel,
            output_dir=tmp_path / "bad-wheel-name-bundle",
        )

    invalid_build_tag_wheel = _write_wheel(tmp_path / "cachet_kv-0.3.0-build-py3-none-any.whl")
    with pytest.raises(ValueError, match="valid wheel filename"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=invalid_build_tag_wheel,
            output_dir=tmp_path / "bad-wheel-build-tag-bundle",
        )

    wrong_filename_distribution_wheel = _write_wheel(
        tmp_path / "other_package-0.2.0-py3-none-any.whl",
        dist_info_prefix="other_package-0.2.0.dist-info",
    )
    with pytest.raises(ValueError, match="filename distribution"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=wrong_filename_distribution_wheel,
            output_dir=tmp_path / "bad-wheel-filename-distribution-bundle",
        )

    non_universal_filename_wheel = _write_wheel(
        tmp_path / "cachet_kv-0.3.0-cp311-cp311-macosx_11_0_arm64.whl"
    )
    with pytest.raises(ValueError, match="filename tags must be py3-none-any"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=non_universal_filename_wheel,
            output_dir=tmp_path / "bad-wheel-filename-tags-bundle",
        )

    valid_named_bad_payload = tmp_path / "cachet_kv-0.3.0-py3-none-any.whl"
    valid_named_bad_payload.write_bytes(b"PK\x03\x04not a valid zip")
    with pytest.raises(ValueError, match="valid wheel zip payload"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=valid_named_bad_payload,
            output_dir=tmp_path / "bad-wheel-payload-bundle",
        )

    empty_wheel_version = _write_wheel(
        tmp_path / "empty-wheel-version" / "cachet_kv-0.3.0-py3-none-any.whl",
        wheel_metadata_lines=(
            "Wheel-Version:",
            "Root-Is-Purelib: true",
            "Tag: py3-none-any",
            "",
        ),
    )
    with pytest.raises(ValueError, match="Wheel-Version must be non-empty"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=empty_wheel_version,
            output_dir=tmp_path / "bad-wheel-empty-wheel-version-bundle",
        )

    non_purelib_wheel = _write_wheel(
        tmp_path / "non-purelib-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        wheel_metadata_lines=(
            "Wheel-Version: 1.0",
            "Root-Is-Purelib: false",
            "Tag: py3-none-any",
            "",
        ),
    )
    with pytest.raises(ValueError, match="Root-Is-Purelib must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=non_purelib_wheel,
            output_dir=tmp_path / "bad-wheel-non-purelib-bundle",
        )

    missing_universal_tag_wheel = _write_wheel(
        tmp_path / "missing-universal-tag-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        wheel_metadata_lines=(
            "Wheel-Version: 1.0",
            "Root-Is-Purelib: true",
            "Tag: py3-none-macosx_11_0_arm64",
            "",
        ),
    )
    with pytest.raises(ValueError, match="Tag must include py3-none-any"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_universal_tag_wheel,
            output_dir=tmp_path / "bad-wheel-missing-universal-tag-bundle",
        )

    missing_record_wheel = _write_wheel(
        tmp_path / "missing-record-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_record=False,
    )
    with pytest.raises(ValueError, match="exactly one .dist-info/RECORD"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_record_wheel,
            output_dir=tmp_path / "bad-wheel-missing-record-bundle",
        )

    empty_record_wheel = _write_wheel(
        tmp_path / "empty-record-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        record_lines=(),
    )
    with pytest.raises(ValueError, match="RECORD must be non-empty"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=empty_record_wheel,
            output_dir=tmp_path / "bad-wheel-empty-record-bundle",
        )

    incomplete_record_wheel = _write_wheel(
        tmp_path / "incomplete-record-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        record_lines=(
            "document_kv_cache/__init__.py,,",
            "cachet_kv-0.3.0.dist-info/METADATA,,",
            "cachet_kv-0.3.0.dist-info/RECORD,,",
        ),
    )
    with pytest.raises(ValueError, match="RECORD must list required wheel files"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=incomplete_record_wheel,
            output_dir=tmp_path / "bad-wheel-incomplete-record-bundle",
        )

    tampered_record_wheel = _write_wheel(
        tmp_path / "tampered-record-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        record_lines=(
            "document_kv_cache/__init__.py,sha256=not-the-real-digest,0",
            "cachet_kv-0.3.0.dist-info/WHEEL,sha256=not-the-real-digest,85",
            "cachet_kv-0.3.0.dist-info/METADATA,sha256=not-the-real-digest,37",
            "cachet_kv-0.3.0.dist-info/RECORD,,",
        ),
    )
    with pytest.raises(ValueError, match="hash must match the wheel payload"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=tampered_record_wheel,
            output_dir=tmp_path / "bad-wheel-tampered-record-bundle",
        )

    unrecorded_document_file_wheel = _write_wheel(
        tmp_path / "unrecorded-document-file-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        extra_entries=(("document_kv_cache/extra_runtime.py", b"UNRECORDED = True\n"),),
    )
    with pytest.raises(ValueError, match="RECORD must list every wheel file"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=unrecorded_document_file_wheel,
            output_dir=tmp_path / "bad-wheel-unrecorded-document-file-bundle",
        )

    with pytest.warns(UserWarning, match="Duplicate name"):
        duplicate_document_member_wheel = _write_wheel(
            tmp_path / "duplicate-document-member-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
            duplicate_entries=(("document_kv_cache/__init__.py", b"DUPLICATE = True\n"),),
        )
    with pytest.raises(ValueError, match="duplicate file paths"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=duplicate_document_member_wheel,
            output_dir=tmp_path / "bad-wheel-duplicate-document-member-bundle",
        )

    with pytest.warns(UserWarning, match="Duplicate name"):
        duplicate_extra_member_wheel = _write_wheel(
            tmp_path / "duplicate-extra-member-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
            extra_entries=(("cachet/extra.py", b""),),
            duplicate_entries=(("cachet/extra.py", b"DUPLICATE = True\n"),),
        )
    with pytest.raises(ValueError, match="duplicate file paths"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=duplicate_extra_member_wheel,
            output_dir=tmp_path / "bad-wheel-duplicate-extra-member-bundle",
        )

    with pytest.warns(UserWarning, match="Duplicate name"):
        duplicate_dist_info_member_wheel = _write_wheel(
            tmp_path / "duplicate-dist-info-member-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
            duplicate_entries=(("cachet_kv-0.3.0.dist-info/WHEEL", b"Wheel-Version: 1.0\n"),),
        )
    with pytest.raises(ValueError, match="duplicate file paths"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=duplicate_dist_info_member_wheel,
            output_dir=tmp_path / "bad-wheel-duplicate-dist-info-member-bundle",
        )

    nested_dist_info_wheel = _write_wheel(
        tmp_path / "nested-dist-info-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        dist_info_prefix="nested/cachet_kv-0.3.0.dist-info",
    )
    with pytest.raises(ValueError, match="root-level .dist-info"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=nested_dist_info_wheel,
            output_dir=tmp_path / "bad-wheel-nested-dist-info-bundle",
        )

    mismatched_dist_info_wheel = _write_wheel(
        tmp_path / "mismatched-dist-info-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        dist_info_prefix="cachet_kv-0.2.1.dist-info",
    )
    with pytest.raises(ValueError, match="match wheel filename"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=mismatched_dist_info_wheel,
            output_dir=tmp_path / "bad-wheel-dist-info-version-bundle",
        )

    wrong_name_wheel = _write_wheel(
        tmp_path / "wrong-name-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        metadata_name="other-package",
    )
    with pytest.raises(ValueError, match="METADATA Name"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=wrong_name_wheel,
            output_dir=tmp_path / "bad-wheel-metadata-name-bundle",
        )

    mismatched_metadata_version_wheel = _write_wheel(
        tmp_path / "mismatched-metadata-version-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        metadata_version="0.2.1",
        dist_info_prefix="cachet_kv-0.3.0.dist-info",
    )
    with pytest.raises(ValueError, match="METADATA Version must match wheel filename"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=mismatched_metadata_version_wheel,
            output_dir=tmp_path / "bad-wheel-metadata-version-mismatch-bundle",
        )

    missing_version_wheel = _write_wheel(
        tmp_path / "missing-version-wheel" / "cachet_kv-0.2.1-py3-none-any.whl",
        metadata_version=None,
        dist_info_prefix="cachet_kv-0.2.1.dist-info",
    )
    with pytest.raises(ValueError, match="METADATA Version"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_version_wheel,
            output_dir=tmp_path / "bad-wheel-metadata-version-bundle",
        )

    missing_license_expression_wheel = _write_wheel(
        tmp_path / "missing-license-expression-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        metadata_license_expression=None,
    )
    with pytest.raises(ValueError, match="License-Expression"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_license_expression_wheel,
            output_dir=tmp_path / "bad-wheel-missing-license-expression-bundle",
        )

    wrong_license_file_metadata_wheel = _write_wheel(
        tmp_path / "wrong-license-file-metadata-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        metadata_license_file="NOTICE",
    )
    with pytest.raises(ValueError, match="License-File"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=wrong_license_file_metadata_wheel,
            output_dir=tmp_path / "bad-wheel-license-file-metadata-bundle",
        )

    missing_license_file_wheel = _write_wheel(
        tmp_path / "missing-license-file-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_license_file=False,
    )
    with pytest.raises(ValueError, match="must contain license file"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_license_file_wheel,
            output_dir=tmp_path / "bad-wheel-missing-license-file-bundle",
        )

    missing_cachet_init_wheel = _write_wheel(
        tmp_path / "missing-cachet-init-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_cachet_init=False,
    )
    with pytest.raises(ValueError, match=r"cachet/__init__\.py"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_cachet_init_wheel,
            output_dir=tmp_path / "bad-wheel-missing-cachet-init-bundle",
        )

    missing_document_init_wheel = _write_wheel(
        tmp_path / "missing-document-init-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_document_init=False,
    )
    with pytest.raises(ValueError, match=r"document_kv_cache/__init__\.py"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_document_init_wheel,
            output_dir=tmp_path / "bad-wheel-missing-document-init-bundle",
        )

    missing_cachet_stub_wheel = _write_wheel(
        tmp_path / "missing-cachet-stub-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_cachet_stub=False,
    )
    with pytest.raises(ValueError, match=r"cachet/__init__\.pyi"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_cachet_stub_wheel,
            output_dir=tmp_path / "bad-wheel-missing-cachet-stub-bundle",
        )

    missing_cachet_typed_marker_wheel = _write_wheel(
        tmp_path / "missing-cachet-typed-marker-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_cachet_typed_marker=False,
    )
    with pytest.raises(ValueError, match=r"cachet/py\.typed"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_cachet_typed_marker_wheel,
            output_dir=tmp_path / "bad-wheel-missing-cachet-typed-marker-bundle",
        )

    missing_document_typed_marker_wheel = _write_wheel(
        tmp_path / "missing-document-typed-marker-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_document_typed_marker=False,
    )
    with pytest.raises(ValueError, match=r"document_kv_cache/py\.typed"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_document_typed_marker_wheel,
            output_dir=tmp_path / "bad-wheel-missing-document-typed-marker-bundle",
        )

    missing_entry_points_wheel = _write_wheel(
        tmp_path / "missing-entry-points-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        include_entry_points=False,
    )
    with pytest.raises(ValueError, match=r"entry_points\.txt"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=missing_entry_points_wheel,
            output_dir=tmp_path / "bad-wheel-missing-entry-points-bundle",
        )

    wrong_script_entries = dict(public_release_bundle.RELEASE_BUNDLE_PACKAGE_CONSOLE_SCRIPTS)
    wrong_script_entries["cachet-release-bundle"] = "document_kv_cache.release_bundle:main"
    wrong_script_wheel = _write_wheel(
        tmp_path / "wrong-script-wheel" / "cachet_kv-0.3.0-py3-none-any.whl",
        entry_points_payload=_wheel_entry_points_payload(wrong_script_entries),
    )
    with pytest.raises(ValueError, match="cachet-release-bundle"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=wrong_script_wheel,
            output_dir=tmp_path / "bad-wheel-wrong-script-bundle",
        )

    with pytest.raises(ValueError, match="PR evidence sidecar ok"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            pr_evidence_jsons=(failed_pr_evidence,),
            output_dir=tmp_path / "bad-pr-evidence-bundle",
        )

    with pytest.raises(ValueError, match="review findings must be resolved"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            pr_evidence_jsons=(unresolved_review_pr_evidence,),
            output_dir=tmp_path / "unresolved-review-pr-evidence-bundle",
        )

    with pytest.raises(ValueError, match="GitHub governance sidecar ok must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=failed_github_governance,
            output_dir=tmp_path / "failed-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="open_pull_requests.unexpected_count must be 0"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=unexpected_open_pr_github_governance,
            output_dir=tmp_path / "unexpected-open-pr-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="open_pull_requests.truncated must be false"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=truncated_open_pr_github_governance,
            output_dir=tmp_path / "truncated-open-pr-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="enforce_admins must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=admin_bypass_github_governance,
            output_dir=tmp_path / "admin-bypass-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="merge_settings must be an object"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=missing_merge_settings_github_governance,
            output_dir=tmp_path / "missing-merge-settings-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="merge_settings must allow squash or rebase merging"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=unsafe_merge_github_governance,
            output_dir=tmp_path / "unsafe-merge-github-governance-bundle",
        )

    with pytest.raises(ValueError, match=r"merge_settings\.allow_auto_merge must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=disabled_auto_merge_github_governance,
            output_dir=tmp_path / "disabled-auto-merge-github-governance-bundle",
        )

    with pytest.raises(ValueError, match=r"merge_settings\.allow_merge_commit must be boolean"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=object_merge_settings_github_governance,
            output_dir=tmp_path / "object-merge-settings-github-governance-bundle",
        )

    for field_name, github_governance_path in missing_merge_setting_github_governance.items():
        with pytest.raises(ValueError, match=rf"merge_settings\.{field_name} must be present"):
            build_release_bundle(
                v1_benchmark_json=artifacts["v1"],
                storage_benchmark_json=artifacts["storage"],
                engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
                engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
                github_governance_json=github_governance_path,
                output_dir=tmp_path / f"missing-{field_name.replace('_', '-')}-github-governance-bundle",
            )

    with pytest.raises(ValueError, match="visibility must be 'public'"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=internal_github_governance,
            output_dir=tmp_path / "internal-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="repository hygiene sidecar ok must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            repository_hygiene_json=failed_repository_hygiene,
            output_dir=tmp_path / "failed-repository-hygiene-bundle",
        )

    with pytest.raises(ValueError, match="repository hygiene sidecar has unsupported keys"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            repository_hygiene_json=raw_repository_hygiene,
            output_dir=tmp_path / "raw-repository-hygiene-bundle",
        )

    with pytest.raises(ValueError, match="must match the current repository hygiene policy"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            repository_hygiene_json=stale_policy_repository_hygiene,
            output_dir=tmp_path / "stale-policy-repository-hygiene-bundle",
        )

    with pytest.raises(ValueError, match="dirty_tracked_paths must be an empty array"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            repository_hygiene_json=dirty_repository_hygiene,
            output_dir=tmp_path / "dirty-repository-hygiene-bundle",
        )

    with pytest.raises(ValueError, match="forbidden_untracked_paths must be an empty array"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            repository_hygiene_json=untracked_repository_hygiene,
            output_dir=tmp_path / "untracked-repository-hygiene-bundle",
        )

    with pytest.raises(ValueError, match="missing_directory_documentation_paths must be an empty array"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            repository_hygiene_json=undocumented_repository_hygiene,
            output_dir=tmp_path / "undocumented-repository-hygiene-bundle",
        )

    with pytest.raises(ValueError, match="unsupported keys"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=raw_response_github_governance,
            output_dir=tmp_path / "raw-response-github-governance-bundle",
        )

    for raw_payload_path, bundle_name in (
        (raw_summary_github_governance, "raw-summary-github-governance-bundle"),
        (raw_branch_protection_github_governance, "raw-branch-protection-github-governance-bundle"),
        (raw_status_checks_github_governance, "raw-status-checks-github-governance-bundle"),
        (raw_pr_reviews_github_governance, "raw-pr-reviews-github-governance-bundle"),
        (raw_merge_settings_github_governance, "raw-merge-settings-github-governance-bundle"),
        (raw_open_pr_github_governance, "raw-open-pr-github-governance-bundle"),
    ):
        with pytest.raises(ValueError, match="unsupported keys"):
            build_release_bundle(
                v1_benchmark_json=artifacts["v1"],
                storage_benchmark_json=artifacts["storage"],
                engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
                github_governance_json=raw_payload_path,
                output_dir=tmp_path / bundle_name,
            )

    with pytest.raises(ValueError, match=r"summary\.description must be a non-empty string"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=raw_allowed_summary_field_github_governance,
            output_dir=tmp_path / "raw-allowed-summary-field-github-governance-bundle",
        )

    with pytest.raises(ValueError, match=r"summary\.description must mention Cachet"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=unbranded_github_governance,
            output_dir=tmp_path / "unbranded-github-governance-bundle",
        )

    with pytest.raises(ValueError, match=r"summary\.topics must include: kv-cache"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=missing_topic_github_governance,
            output_dir=tmp_path / "missing-topic-github-governance-bundle",
        )
    with pytest.raises(ValueError, match=r"summary\.repository must end with '/cachet'"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=stale_repository_github_governance,
            output_dir=tmp_path / "stale-repository-github-governance-bundle",
        )
    with pytest.raises(ValueError, match=r"summary\.homepage must mention Cachet"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=stale_homepage_github_governance,
            output_dir=tmp_path / "stale-homepage-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="contexts must be an array of strings"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            github_governance_json=raw_contexts_github_governance,
            output_dir=tmp_path / "raw-contexts-github-governance-bundle",
        )

    with pytest.raises(ValueError, match="benchmark plan execution sidecar ok"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            plan_execution_jsons=(failed_plan_execution,),
            output_dir=tmp_path / "bad-plan-execution-bundle",
        )

    bad_returncode_record = _plan_execution_record(ok=True)
    bad_returncode_record["commands"][0]["returncode"] = False
    bad_returncode_path = _write_json(tmp_path / "bad-plan-returncode.json", bad_returncode_record)
    with pytest.raises(ValueError, match=r"commands\[0\]\.returncode"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            plan_execution_jsons=(bad_returncode_path,),
            output_dir=tmp_path / "bad-plan-returncode-bundle",
        )

    with pytest.raises(ValueError, match="Databricks run status sidecar succeeded"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(failed_run_status,),
            output_dir=tmp_path / "bad-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="raw Jobs API response"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(raw_response_run_status,),
            output_dir=tmp_path / "raw-response-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="submit_payload must be an object"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(missing_submit_payload_status,),
            output_dir=tmp_path / "missing-submit-payload-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="active_task_key must be null for successful terminal runs"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(active_task_key_status,),
            output_dir=tmp_path / "active-taskkey-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="aws_single_node_gpu_type"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(unsupported_gpu_submit_payload_status,),
            output_dir=tmp_path / "unsupported-gpu-submit-payload-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match=r"submit_payload\.tasks\[0\]\.purpose must be a non-empty string"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(missing_purpose_submit_payload_status,),
            output_dir=tmp_path / "missing-purpose-submit-payload-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match=r"submit_payload\.spark_versions must match submit_payload\.tasks"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(stale_summary_submit_payload_status,),
            output_dir=tmp_path / "stale-summary-submit-payload-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="tasks must be a non-empty array"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(empty_tasks_status,),
            output_dir=tmp_path / "empty-tasks-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="unsupported keys"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(nested_raw_status,),
            output_dir=tmp_path / "nested-raw-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="state_message must be a string or null"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(raw_object_in_allowed_field,),
            output_dir=tmp_path / "raw-object-in-allowed-field-databricks-status-bundle",
        )

    with pytest.raises(ValueError, match="wrapper.action must be 'get'"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            databricks_run_status_jsons=(raw_object_in_wrapper_action,),
            output_dir=tmp_path / "raw-object-in-wrapper-action-databricks-status-bundle",
        )


def _package_wheel_issues(wheel: Path) -> tuple[str, ...]:
    return public_release_bundle._package_wheel_issues(  # noqa: SLF001
        str(wheel),
        wheel.read_bytes(),
        expected_version="0.3.0",
    )


def test_package_wheel_console_scripts_match_pyproject_scripts() -> None:
    pyproject = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert public_release_bundle.RELEASE_BUNDLE_PACKAGE_CONSOLE_SCRIPTS == pyproject["project"]["scripts"]


def test_package_wheel_layout_accepts_only_release_packages_and_dist_info(tmp_path: Path) -> None:
    valid_wheel = _write_wheel(tmp_path / "valid" / "cachet_kv-0.3.0-py3-none-any.whl")
    assert _package_wheel_issues(valid_wheel) == ()

    for label, member_name in (
        ("cachet-module", "cachet/extra.py"),
        ("document-module", "document_kv_cache/extra.py"),
        ("vllm-package", "vllm_kv_injection/__init__.py"),
        ("sglang-package", "sglang_kv_injection/__init__.py"),
        ("dist-info-file", "cachet_kv-0.3.0.dist-info/licenses/NOTICE"),
    ):
        accepted = _write_wheel_with_recorded_extra(
            valid_wheel,
            tmp_path / f"accepted-{label}" / valid_wheel.name,
            member_name=member_name,
            payload=b"",
            external_attr=None,
            create_system=None,
        )
        assert _package_wheel_issues(accepted) == (), label

    top_level_issue = (
        "package wheel artifact top-level entries must be limited to 'cachet', "
        "'cachet_kv-0.3.0.dist-info', 'document_kv_cache', 'sglang_kv_injection', "
        "'vllm_kv_injection'; found "
    )
    install_scheme_issue = (
        "package wheel artifact must not install packages through .data/purelib or .data/platlib: "
    )
    for label, member_name, expected_issue in (
        ("extra-package", "other_pkg/__init__.py", f"{top_level_issue}'other_pkg'"),
        ("top-level-module", "other_module.py", f"{top_level_issue}'other_module.py'"),
        (
            "data-purelib",
            "cachet_kv-0.3.0.data/purelib/other_pkg/__init__.py",
            f"{install_scheme_issue}'cachet_kv-0.3.0.data/purelib/other_pkg'",
        ),
        (
            "data-platlib",
            "cachet_kv-0.3.0.data/platlib/cachet/__init__.py",
            f"{install_scheme_issue}'cachet_kv-0.3.0.data/platlib/cachet'",
        ),
        (
            "data-scripts",
            "cachet_kv-0.3.0.data/scripts/other-tool",
            f"{top_level_issue}'cachet_kv-0.3.0.data'",
        ),
    ):
        rejected = _write_wheel_with_recorded_extra(
            valid_wheel,
            tmp_path / f"rejected-{label}" / valid_wheel.name,
            member_name=member_name,
            payload=b"",
            external_attr=None,
            create_system=None,
        )
        assert _package_wheel_issues(rejected) == (expected_issue,), label


def test_build_release_bundle_rejects_package_wheel_with_extra_top_level_package(tmp_path):
    source_dir = tmp_path / "sources"
    artifacts = _write_release_ready_artifacts(source_dir)
    valid_wheel = _write_wheel(tmp_path / "valid" / "cachet_kv-0.3.0-py3-none-any.whl")
    extra_package_wheel = _write_wheel_with_recorded_extra(
        valid_wheel,
        source_dir / valid_wheel.name,
        member_name="other_pkg/__init__.py",
        payload=b"",
        external_attr=None,
        create_system=None,
    )

    with pytest.raises(ValueError, match="top-level entries must be limited to"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            package_wheel=extra_package_wheel,
            output_dir=tmp_path / "bundle",
        )


def test_package_wheel_console_scripts_must_equal_release_console_scripts(tmp_path: Path) -> None:
    expected_scripts = dict(public_release_bundle.RELEASE_BUNDLE_PACKAGE_CONSOLE_SCRIPTS)
    valid_wheel = _write_wheel(
        tmp_path / "valid" / "cachet_kv-0.3.0-py3-none-any.whl",
        entry_points_payload=_wheel_entry_points_payload(expected_scripts),
    )
    assert _package_wheel_issues(valid_wheel) == ()

    extra_script_wheel = _write_wheel(
        tmp_path / "extra-script" / "cachet_kv-0.3.0-py3-none-any.whl",
        entry_points_payload=_wheel_entry_points_payload(
            {**expected_scripts, "other-tool": "cachet.release_bundle:main"}
        ),
    )
    assert _package_wheel_issues(extra_script_wheel) == (
        "package wheel artifact entry_points.txt must not include unexpected console script 'other-tool'",
    )

    missing_script_wheel = _write_wheel(
        tmp_path / "missing-script" / "cachet_kv-0.3.0-py3-none-any.whl",
        entry_points_payload=_wheel_entry_points_payload(
            {name: target for name, target in expected_scripts.items() if name != "cachet-sglang-smoke"}
        ),
    )
    assert _package_wheel_issues(missing_script_wheel) == (
        "package wheel artifact entry_points.txt must include 'cachet-sglang-smoke'",
    )


def test_package_wheel_structure_rejects_record_closed_path_and_mode_adversaries(
    tmp_path: Path,
) -> None:
    valid_wheel = _write_wheel(
        tmp_path / "valid" / "cachet_kv-0.3.0-py3-none-any.whl"
    )
    assert (
        public_release_bundle._package_wheel_issues(  # noqa: SLF001
            str(valid_wheel),
            valid_wheel.read_bytes(),
            expected_version="0.3.0",
        )
        == ()
    )

    cases = (
        ("absolute", "/escape.py", b"ESCAPE = True\n", None, None, "relative POSIX"),
        ("traversal", "../escape.py", b"ESCAPE = True\n", None, None, "canonical and safe"),
        ("dot", "cachet/./dot.py", b"DOT = True\n", None, None, "canonical and safe"),
        ("backslash", "cachet\\escape.py", b"ESCAPE = True\n", None, None, "relative POSIX"),
        ("drive", "C:/escape.py", b"ESCAPE = True\n", None, None, "canonical and safe"),
        ("empty-component", "cachet//alias.py", b"ALIAS = True\n", None, None, "canonical and safe"),
        ("case-alias", "cachet/__INIT__.py", b"ALIAS = True\n", None, None, "aliasing paths"),
        ("file-parent", "cachet", b"NOT_A_DIRECTORY = True\n", None, None, "file as a directory"),
        ("case-parent", "Cachet", b"NOT_A_DIRECTORY = True\n", None, None, "file as a directory"),
        ("non-nfc", "cachet/e\u0301.py", b"NFC = False\n", None, None, "canonical and safe"),
        ("control", "cachet/control\x01.py", b"CONTROL = True\n", None, None, "canonical and safe"),
        ("trailing-dot", "cachet/__init__.py.", b"ALIAS = True\n", None, None, "canonical and safe"),
        ("trailing-space", "cachet/alias.py ", b"ALIAS = True\n", None, None, "canonical and safe"),
        ("reserved-device", "cachet/CON.py", b"DEVICE = True\n", None, None, "canonical and safe"),
        ("reserved-superscript", "cachet/COM\u00b9.py", b"DEVICE = True\n", None, None, "canonical and safe"),
        ("oversized-component", f"cachet/{'a' * 256}.py", b"LONG = True\n", None, None, "canonical and safe"),
        ("question", "cachet/a?b.py", b"INVALID = True\n", None, None, "canonical and safe"),
        ("star", "cachet/a*b.py", b"INVALID = True\n", None, None, "canonical and safe"),
        ("less", "cachet/a<b.py", b"INVALID = True\n", None, None, "canonical and safe"),
        ("greater", "cachet/a>b.py", b"INVALID = True\n", None, None, "canonical and safe"),
        ("pipe", "cachet/a|b.py", b"INVALID = True\n", None, None, "canonical and safe"),
        ("quote", 'cachet/a"b.py', b"INVALID = True\n", None, None, "canonical and safe"),
        (
            "symlink",
            "cachet/symlink.py",
            b"cachet/__init__.py",
            (stat.S_IFLNK | 0o777) << 16,
            3,
            "regular file",
        ),
        ("fifo", "cachet/fifo", b"", (stat.S_IFIFO | 0o600) << 16, 3, "regular file"),
        ("executable", "cachet/tool.py", b"", (stat.S_IFREG | 0o755) << 16, 3, "mode 0600 or 0644"),
        ("writable", "cachet/writable.py", b"", (stat.S_IFREG | 0o666) << 16, 3, "mode 0600 or 0644"),
        ("dos", "cachet/dos.py", b"", 0o600 << 16, 0, "Unix external attributes"),
        ("directory", "cachet/empty/", b"", None, None, "regular file"),
        (
            "foreign-record",
            "nested/evil.dist-info/RECORD",
            b"",
            None,
            None,
            "expected root-level .dist-info",
        ),
        (
            "case-foreign-record",
            "nested/evil.DIST-INFO/RECORD",
            b"",
            None,
            None,
            "expected root-level .dist-info",
        ),
    )
    for label, member_name, payload, external_attr, create_system, expected_issue in cases:
        adversarial = _write_wheel_with_recorded_extra(
            valid_wheel,
            tmp_path / label / "cachet_kv-0.3.0-py3-none-any.whl",
            member_name=member_name,
            payload=payload,
            external_attr=external_attr,
            create_system=create_system,
        )
        issues = public_release_bundle._package_wheel_issues(  # noqa: SLF001
            str(adversarial),
            adversarial.read_bytes(),
            expected_version="0.3.0",
        )
        assert any(expected_issue in issue for issue in issues), (label, issues)

    sized_record_self = _write_wheel_with_sized_record_self(
        valid_wheel,
        tmp_path / "sized-record-self" / valid_wheel.name,
    )
    assert any(
        "self path" in issue and "empty hash and size" in issue
        for issue in public_release_bundle._package_wheel_issues(  # noqa: SLF001
            str(sized_record_self),
            sized_record_self.read_bytes(),
            expected_version="0.3.0",
        )
    )

    local_header_mismatch = tmp_path / "local-header" / valid_wheel.name
    local_header_mismatch.parent.mkdir(parents=True)
    malformed = bytearray(valid_wheel.read_bytes())
    with zipfile.ZipFile(valid_wheel) as wheel_zip:
        info = wheel_zip.getinfo("cachet/__init__.py")
        central_start = wheel_zip.start_dir
    local_name_offset = info.header_offset + 30
    malformed[local_name_offset] = ord("d")
    local_header_mismatch.write_bytes(malformed)
    local_header_issues = public_release_bundle._package_wheel_issues(  # noqa: SLF001
        str(local_header_mismatch),
        local_header_mismatch.read_bytes(),
        expected_version="0.3.0",
    )
    assert local_header_issues

    for label, field_offset, value in (
        ("version", 4, 19),
        ("flag", 6, 0x08),
        ("method", 8, 99),
        ("time", 10, 1),
        ("date", 12, 1),
        ("crc", 14, 1),
        ("compressed-size", 18, 1),
        ("file-size", 22, 1),
        ("extra-size", 28, 1),
    ):
        mutated_path = tmp_path / f"local-{label}" / valid_wheel.name
        mutated_path.parent.mkdir(parents=True)
        mutated = bytearray(valid_wheel.read_bytes())
        width = 2 if field_offset in {4, 6, 8, 10, 12, 28} else 4
        mutated[info.header_offset + field_offset : info.header_offset + field_offset + width] = (
            value.to_bytes(width, "little")
        )
        mutated_path.write_bytes(mutated)
        assert public_release_bundle._package_wheel_issues(  # noqa: SLF001
            str(mutated_path),
            mutated_path.read_bytes(),
            expected_version="0.3.0",
        )

    for label, field_offset, value in (
        ("made-version", 4, (3 << 8) | 19),
        ("extract-version", 6, 19),
        ("time", 12, 1),
        ("date", 14, 1),
        ("internal-attr", 36, 1),
    ):
        mutated_path = tmp_path / f"central-{label}" / valid_wheel.name
        mutated_path.parent.mkdir(parents=True)
        mutated = bytearray(valid_wheel.read_bytes())
        mutated[central_start + field_offset : central_start + field_offset + 2] = (
            value.to_bytes(2, "little")
        )
        mutated_path.write_bytes(mutated)
        assert public_release_bundle._package_wheel_issues(  # noqa: SLF001
            str(mutated_path),
            mutated_path.read_bytes(),
            expected_version="0.3.0",
        )

    valid_payload = valid_wheel.read_bytes()
    for label, payload in (
        ("trailing-byte", valid_payload + b"X"),
        ("extra-end-record", valid_payload + valid_payload[-22:]),
    ):
        ambiguous = tmp_path / label / valid_wheel.name
        ambiguous.parent.mkdir(parents=True)
        ambiguous.write_bytes(payload)
        assert public_release_bundle._package_wheel_issues(  # noqa: SLF001
            str(ambiguous),
            ambiguous.read_bytes(),
            expected_version="0.3.0",
        )

    central_size_tamper = tmp_path / "central-size" / valid_wheel.name
    central_size_tamper.parent.mkdir(parents=True)
    malformed_central = bytearray(valid_payload)
    malformed_central[-10:-6] = (1).to_bytes(4, "little")
    central_size_tamper.write_bytes(malformed_central)
    assert public_release_bundle._package_wheel_issues(  # noqa: SLF001
        str(central_size_tamper),
        central_size_tamper.read_bytes(),
        expected_version="0.3.0",
    )


def test_build_release_bundle_rejects_existing_outputs_without_overwrite(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    bundle_dir = tmp_path / "bundle"

    build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        output_dir=bundle_dir,
    )

    with pytest.raises(FileExistsError, match="already exists"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            output_dir=bundle_dir,
        )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        output_dir=bundle_dir,
        overwrite=True,
    )

    assert len(bundle.artifacts) == 6


def test_build_release_bundle_rejects_inputs_that_fail_release_evidence_validation(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    bad_v1_record = _v1_record(ok=True)
    bad_v1_record["record_type"] = "document_kv.benchmark_summary.v1"
    _write_json(Path(artifacts["v1"]), bad_v1_record)

    with pytest.raises(ValueError, match="v1 benchmark record_type"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            output_dir=tmp_path / "bundle",
        )

    assert not (tmp_path / "bundle" / RELEASE_BUNDLE_MANIFEST_FILENAME).exists()


def test_build_release_bundle_rejects_failed_release_evidence_or_preflight_sidecars(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    failed_evidence_path = _write_json(
        tmp_path / "failed-evidence.json",
        {
            "record_type": "document_kv.release_evidence.v1",
            "ok": False,
            "v1_benchmark_ok": True,
            "storage_benchmark_ok": True,
            "engine_probe_backends": ["vllm", "sglang"],
            "missing_engine_probe_backends": [],
            "duplicate_engine_probe_backends": [],
            "invalid_engine_probe_records": [],
            "issues": ["not ready"],
        },
    )
    failed_preflight_path = _write_json(
        tmp_path / "failed-preflight.json",
        {
            "record_type": "document_kv.release_evidence_inputs.v1",
            "ok": False,
            "required_engine_probe_backends": ["vllm", "sglang"],
            "missing_paths": ["missing.json"],
            "unreadable_paths": [],
            "missing_engine_probe_backends": [],
            "issues": ["missing input paths: missing.json"],
        },
    )

    with pytest.raises(ValueError, match="release evidence sidecar ok must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            release_evidence_json=failed_evidence_path,
            output_dir=tmp_path / "evidence-bundle",
        )

    with pytest.raises(ValueError, match="preflight sidecar ok must be true"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            preflight_json=failed_preflight_path,
            output_dir=tmp_path / "preflight-bundle",
        )


def test_build_release_bundle_rejects_preflight_sidecars_with_invalid_record_type_paths(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    invalid_preflight_record = json.loads(artifacts["preflight"].read_text(encoding="utf-8"))
    invalid_preflight_record["invalid_record_type_paths"] = [str(artifacts["vllm"])]
    invalid_preflight_path = _write_json(
        tmp_path / "invalid-record-type-preflight.json",
        invalid_preflight_record,
    )

    with pytest.raises(ValueError, match="preflight sidecar invalid_record_type_paths must be empty"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            preflight_json=invalid_preflight_path,
            output_dir=tmp_path / "invalid-record-type-preflight-bundle",
        )


def test_build_release_bundle_rejects_release_evidence_or_preflight_sidecars_with_extra_keys(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    release_evidence_record = json.loads(artifacts["evidence"].read_text(encoding="utf-8"))
    release_evidence_record["debug"] = {"accepted": False}
    release_evidence_path = _write_json(
        tmp_path / "release-evidence-extra-key.json",
        release_evidence_record,
    )
    preflight_record = json.loads(artifacts["preflight"].read_text(encoding="utf-8"))
    preflight_record["debug"] = {"accepted": False}
    preflight_path = _write_json(
        tmp_path / "preflight-extra-key.json",
        preflight_record,
    )

    with pytest.raises(ValueError, match="release evidence sidecar has unsupported keys"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            release_evidence_json=release_evidence_path,
            output_dir=tmp_path / "release-evidence-extra-key-bundle",
        )

    with pytest.raises(ValueError, match="preflight sidecar has unsupported keys"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            preflight_json=preflight_path,
            output_dir=tmp_path / "preflight-extra-key-bundle",
        )


def test_build_release_bundle_rejects_stale_release_evidence_or_preflight_sidecars(tmp_path):
    current_artifacts = _write_release_ready_artifacts(tmp_path / "current")
    stale_artifacts = _write_release_ready_artifacts(tmp_path / "stale")

    with pytest.raises(ValueError, match="artifact_sources must match"):
        build_release_bundle(
            v1_benchmark_json=current_artifacts["v1"],
            storage_benchmark_json=current_artifacts["storage"],
            engine_probe_jsons=(current_artifacts["vllm"], current_artifacts["sglang"]),
            engine_actions_jsons=(current_artifacts["vllm_actions"], current_artifacts["sglang_actions"]),
            release_evidence_json=stale_artifacts["evidence"],
            output_dir=tmp_path / "stale-evidence-bundle",
        )

    with pytest.raises(ValueError, match="input_files must match"):
        build_release_bundle(
            v1_benchmark_json=current_artifacts["v1"],
            storage_benchmark_json=current_artifacts["storage"],
            engine_probe_jsons=(current_artifacts["vllm"], current_artifacts["sglang"]),
            engine_actions_jsons=(current_artifacts["vllm_actions"], current_artifacts["sglang_actions"]),
            preflight_json=stale_artifacts["preflight"],
            output_dir=tmp_path / "stale-preflight-bundle",
        )


def test_build_release_bundle_rejects_release_evidence_for_changed_same_path_artifacts(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    changed_v1_record = _v1_record(ok=True)
    changed_v1_record["audit_note"] = "same path, new content"
    _write_json(Path(artifacts["v1"]), changed_v1_record)

    with pytest.raises(ValueError, match="artifact_sources must match"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
            engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            release_evidence_json=artifacts["evidence"],
            output_dir=tmp_path / "changed-artifact-bundle",
        )


def test_build_release_bundle_accepts_release_evidence_without_source_fingerprints(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    unfingerprinted_evidence_record = json.loads(Path(artifacts["evidence"]).read_text(encoding="utf-8"))
    for source in unfingerprinted_evidence_record["artifact_sources"]:
        source.pop("size_bytes")
        source.pop("sha256")
    unfingerprinted_evidence_path = _write_json(
        tmp_path / "unfingerprinted-release-evidence.json",
        unfingerprinted_evidence_record,
    )

    bundle = build_release_bundle(
        v1_benchmark_json=artifacts["v1"],
        storage_benchmark_json=artifacts["storage"],
        engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
        release_evidence_json=unfingerprinted_evidence_path,
        output_dir=tmp_path / "unfingerprinted-evidence-bundle",
    )

    assert any(artifact.role == "release_evidence" for artifact in bundle.artifacts)


def test_build_release_bundle_preflights_output_collisions_before_copying(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    bundle_dir = tmp_path / "bundle"
    bundle_dir.mkdir()
    (bundle_dir / "storage_benchmark.json").write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError, match="storage_benchmark.json"):
        build_release_bundle(
            v1_benchmark_json=artifacts["v1"],
            storage_benchmark_json=artifacts["storage"],
            engine_probe_jsons=(artifacts["vllm"], artifacts["sglang"]),
        engine_actions_jsons=(artifacts["vllm_actions"], artifacts["sglang_actions"]),
            output_dir=bundle_dir,
        )

    assert not (bundle_dir / "v1_benchmark.json").exists()
    assert not (bundle_dir / RELEASE_BUNDLE_MANIFEST_FILENAME).exists()


def test_release_bundle_rejects_non_object_json_artifacts(tmp_path):
    v1_path = tmp_path / "v1.json"
    storage_path = _write_record(tmp_path / "storage.json", "document_kv.storage_benchmark.v1")
    v1_path.write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="JSON root must be an object"):
        build_release_bundle(
            v1_benchmark_json=v1_path,
            storage_benchmark_json=storage_path,
            output_dir=tmp_path / "bundle",
        )


def test_release_bundle_dataclasses_validate_json_safe_schema():
    artifact = ReleaseBundleArtifact(
        role="engine_probe",
        source_path="vllm.json",
        bundled_path="engine_probe_01_vllm.json",
        size_bytes=128,
        sha256="a" * 64,
        backend="vllm",
    )
    launch_config_artifact = ReleaseBundleArtifact(
        role="engine_launch_config",
        source_path="vllm-launch.json",
        bundled_path="engine_launch_config_01_vllm.json",
        size_bytes=128,
        sha256="b" * 64,
        backend="vllm",
    )
    bundle = ReleaseBundle(
        output_dir="/tmp/bundle",
        manifest_path="/tmp/bundle/manifest.json",
        artifacts=[artifact, launch_config_artifact],
    )

    assert bundle.artifacts == (artifact, launch_config_artifact)

    with pytest.raises(ValueError, match="Unsupported release bundle artifact role"):
        ReleaseBundleArtifact(role="dataset", source_path="x", bundled_path="x", size_bytes=1, sha256="a")
    with pytest.raises(ValueError, match="source_path"):
        ReleaseBundleArtifact(role="v1_benchmark", source_path="", bundled_path="x", size_bytes=1, sha256="a")
    with pytest.raises(ValueError, match="sha256"):
        ReleaseBundleArtifact(role="v1_benchmark", source_path="x", bundled_path="x", size_bytes=1, sha256="a")
    with pytest.raises(ValueError, match="size_bytes"):
        ReleaseBundleArtifact(role="v1_benchmark", source_path="x", bundled_path="x", size_bytes=-1, sha256="a" * 64)
    with pytest.raises(ValueError, match="backend can only"):
        ReleaseBundleArtifact(
            role="v1_benchmark",
            source_path="x",
            bundled_path="x",
            size_bytes=1,
            sha256="a" * 64,
            backend="vllm",
        )
    with pytest.raises(ValueError, match="provided together"):
        ReleaseBundleArtifact(
            role="package_wheel",
            source_path="x",
            bundled_path="x",
            size_bytes=1,
            sha256="a" * 64,
            package_name="cachet-kv",
        )
    with pytest.raises(ValueError, match="package identity can only"):
        ReleaseBundleArtifact(
            role="v1_benchmark",
            source_path="x",
            bundled_path="x",
            size_bytes=1,
            sha256="a" * 64,
            package_name="cachet-kv",
            package_version="0.3.0",
        )
    with pytest.raises(TypeError, match="artifacts"):
        ReleaseBundle(output_dir="/tmp/bundle", manifest_path="/tmp/bundle/manifest.json", artifacts=(object(),))


def test_public_release_bundle_cli_writes_manifest_and_output_json(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    compatibility_benchmark = _write_json(
        tmp_path / "g5-v1-benchmark.json",
        _v1_record(ok=True, hardware_target="aws-g5-a10g"),
    )
    compatibility_status = _write_json(
        tmp_path / "g5-run-status.json",
        _databricks_run_status_cli_record(succeeded=True, node_type_id="g5.8xlarge"),
    )
    github_governance = _write_json(tmp_path / "github-governance.json", _github_governance_cli_record(ok=True))
    dependency_freshness = _write_json(
        tmp_path / "dependency-freshness.json",
        _dependency_freshness_record(ok=True),
    )
    native_probe_factories = _write_json(
        tmp_path / "native-probe-factories.json",
        _native_probe_factories_record(),
    )
    output_json = tmp_path / "bundle-record.json"
    bundle_dir = tmp_path / "bundle"

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "document_kv_cache.release_bundle",
            "--v1-benchmark-json",
            str(artifacts["v1"]),
            "--compatibility-benchmark-json",
            str(compatibility_benchmark),
            "--compatibility-databricks-run-status-json",
            str(compatibility_status),
            "--storage-benchmark-json",
            str(artifacts["storage"]),
            "--engine-probe-json",
            str(artifacts["vllm"]),
            "--engine-probe-json",
            str(artifacts["sglang"]),
            "--engine-actions-json",
            str(artifacts["vllm_actions"]),
            "--engine-actions-json",
            str(artifacts["sglang_actions"]),
            "--github-governance-json",
            str(github_governance),
            "--dependency-freshness-json",
            str(dependency_freshness),
            "--native-probe-factories-json",
            str(native_probe_factories),
            "--output-dir",
            str(bundle_dir),
            "--output-json",
            str(output_json),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    assert completed.returncode == 0
    assert completed.stdout == ""
    assert json.loads(output_json.read_text(encoding="utf-8")) == json.loads(
        (bundle_dir / RELEASE_BUNDLE_MANIFEST_FILENAME).read_text(encoding="utf-8")
    )
    record = json.loads(output_json.read_text(encoding="utf-8"))
    assert record["artifacts"][1]["role"] == "compatibility_benchmark"
    assert record["artifacts"][1]["record_type"] == BENCHMARK_RUN_RECORD_TYPE
    assert record["artifacts"][-4]["role"] == "compatibility_databricks_run_status"
    assert record["artifacts"][-4]["record_type"] == DATABRICKS_RUN_STATUS_RECORD_TYPE
    assert record["artifacts"][-3]["role"] == "dependency_freshness"
    assert record["artifacts"][-3]["record_type"] == DEPENDENCY_FRESHNESS_RECORD_TYPE
    assert record["artifacts"][-2]["role"] == "github_governance"
    assert record["artifacts"][-2]["record_type"] == GITHUB_REPOSITORY_GOVERNANCE_RECORD_TYPE
    assert record["artifacts"][-1]["role"] == "native_probe_factories"
    assert record["artifacts"][-1]["record_type"] == NATIVE_PROBE_FACTORIES_RECORD_TYPE


def test_public_release_bundle_cli_rejects_unresolved_pr_evidence(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    unresolved_review_pr_evidence_record = _pr_evidence_record(ok=True)
    unresolved_review_pr_evidence_record["review_outcome"] = "findings_resolved"
    unresolved_review_pr_evidence_record["review_findings_resolved"] = False
    unresolved_review_pr_evidence = _write_json(
        tmp_path / "unresolved-review-pr-evidence.json",
        unresolved_review_pr_evidence_record,
    )

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "document_kv_cache.release_bundle",
            "--v1-benchmark-json",
            str(artifacts["v1"]),
            "--storage-benchmark-json",
            str(artifacts["storage"]),
            "--engine-probe-json",
            str(artifacts["vllm"]),
            "--engine-probe-json",
            str(artifacts["sglang"]),
            "--pr-evidence-json",
            str(unresolved_review_pr_evidence),
            "--output-dir",
            str(tmp_path / "bundle"),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "review findings must be resolved" in completed.stderr
    assert not (tmp_path / "bundle" / RELEASE_BUNDLE_MANIFEST_FILENAME).exists()


def test_public_release_bundle_cli_rejects_pr_evidence_without_pull_request_identity(tmp_path):
    artifacts = _write_release_ready_artifacts(tmp_path / "sources")
    anonymous_pr_evidence_record = _pr_evidence_record(ok=True)
    del anonymous_pr_evidence_record["pull_request_number"]
    del anonymous_pr_evidence_record["pull_request_url"]
    anonymous_pr_evidence = _write_json(
        tmp_path / "anonymous-pr-evidence.json",
        anonymous_pr_evidence_record,
    )

    env = {
        **os.environ,
        "PYTHONPATH": str(REPO_ROOT / "src"),
    }
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "document_kv_cache.release_bundle",
            "--v1-benchmark-json",
            str(artifacts["v1"]),
            "--storage-benchmark-json",
            str(artifacts["storage"]),
            "--engine-probe-json",
            str(artifacts["vllm"]),
            "--engine-probe-json",
            str(artifacts["sglang"]),
            "--pr-evidence-json",
            str(anonymous_pr_evidence),
            "--output-dir",
            str(tmp_path / "bundle"),
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "PR evidence sidecar pull_request_number must be a positive integer" in completed.stderr
    assert "PR evidence sidecar pull_request_url must be non-empty" in completed.stderr


@pytest.mark.parametrize(
    "module_name",
    ("document_kv_cache.release_bundle", "cachet.release_bundle"),
)
def test_release_bundle_cli_help_documents_strict_release_requirements(module_name):
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
    completed = subprocess.run(
        [sys.executable, "-m", module_name, "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    help_text = " ".join(completed.stdout.split())

    assert "--require-complete-v1" in completed.stdout
    assert "--compatibility-benchmark-json" in completed.stdout
    assert "--requirements-matrix-md" in completed.stdout
    assert "the publication benchmark evidence gate sidecar" in help_text
    assert "Databricks status for benchmark/storage/engine-probe runs" in help_text
    assert "vLLM/SGLang native engine probes, connector actions, and launch configs" in help_text
    assert "supported native probe factory diagnostics" in help_text
    assert "V1 requirements matrix" in help_text


def _write_record(path: Path, record_type: str, *, backend: str | None = None) -> Path:
    record = {
        "record_type": record_type,
        "payload": path.stem,
    }
    if backend is not None:
        record["backend"] = backend
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _write_release_ready_artifacts(
    source_dir: Path,
    *,
    suite_id: str = "v1-suite",
    hardware_target: str = "aws-g6-l4",
    benchmark_evidence_gate: bool = False,
) -> dict[str, Path]:
    source_dir.mkdir(parents=True, exist_ok=True)
    v1_record = (
        _gated_v1_record(suite_id=suite_id, hardware_target=hardware_target)
        if benchmark_evidence_gate
        else _v1_record(ok=True, suite_id=suite_id, hardware_target=hardware_target)
    )
    paths = {
        "v1": _write_json(source_dir / "v1.json", v1_record),
        "storage": _write_json(source_dir / "storage.json", _storage_record(ok=True)),
        "vllm": _write_json(source_dir / "vllm-probe.json", _probe_record(ServingBackend.VLLM)),
        "sglang": _write_json(source_dir / "sglang-probe.json", _probe_record(ServingBackend.SGLANG)),
        "vllm_actions": _write_json(source_dir / "vllm-actions.json", _actions_record(ServingBackend.VLLM)),
        "sglang_actions": _write_json(source_dir / "sglang-actions.json", _actions_record(ServingBackend.SGLANG)),
        "vllm_launch": _write_json(source_dir / "vllm-launch-config.json", _launch_config_record(ServingBackend.VLLM)),
        "sglang_launch": _write_json(
            source_dir / "sglang-launch-config.json",
            _launch_config_record(ServingBackend.SGLANG),
        ),
        "sglang_live_v1": _write_json(
            source_dir / "sglang-live-v1-benchmark.json",
            _sglang_live_v1_benchmark_record(ok=True),
        ),
    }
    if benchmark_evidence_gate:
        paths["gate"] = _write_json(source_dir / "benchmark-gate.json", v1_record["evidence_gate"])
    evidence = evaluate_release_evidence_files(
        v1_benchmark_json=paths["v1"],
        storage_benchmark_json=paths["storage"],
        engine_probe_jsons=(paths["vllm"], paths["sglang"]),
        engine_actions_jsons=(paths["vllm_actions"], paths["sglang_actions"]),
        benchmark_evidence_gate_json=paths.get("gate"),
    )
    status = inspect_release_evidence_input_files(
        v1_benchmark_json=paths["v1"],
        storage_benchmark_json=paths["storage"],
        engine_probe_jsons=(paths["vllm"], paths["sglang"]),
        engine_actions_jsons=(paths["vllm_actions"], paths["sglang_actions"]),
        benchmark_evidence_gate_json=paths.get("gate"),
    )
    paths["evidence"] = source_dir / "release-evidence.json"
    paths["preflight"] = source_dir / "release-inputs.json"
    write_release_evidence_json(evidence, paths["evidence"])
    write_release_evidence_input_status_json(status, paths["preflight"])
    return paths


def _v1_record(*, ok: bool, suite_id: str = "v1-suite", hardware_target: str = "aws-g6-l4"):
    datasets = ("biography", "hotpotqa", "musique", "niah")
    arms = ("baseline_prefill", "document_kv_cache")
    return {
        "record_type": BENCHMARK_RUN_RECORD_TYPE,
        "suite": {
            "suite_id": suite_id,
            "hardware_target": hardware_target,
            "model_id": "qwen3:4b-instruct",
            "datasets": list(datasets),
            "examples": len(datasets),
        },
        "measurements": [_v1_measurement_record(dataset, arm) for dataset in datasets for arm in arms],
        "report_rows": [_v1_report_row_record(dataset, arm) for dataset in datasets for arm in arms],
        "comparisons": [
            {
                "dataset": dataset,
                "baseline_arm_id": "baseline_prefill",
                "cache_arm_id": "document_kv_cache",
                "ttft_speedup": 1.0,
                "time_to_completion_speedup": 1.0,
                "exact_match_delta": 0.0,
                "answer_found_delta": 0.0,
            }
            for dataset in datasets
        ],
        "v1_evidence": {
            "ok": ok,
            "required_datasets": list(datasets),
            "duplicate_required_datasets": [],
            "duplicate_report_rows": [],
            "duplicate_comparisons": [],
            "missing_report_rows": [],
            "missing_comparisons": [],
            "comparisons_without_metrics": [],
            "rows_without_successful_requests": [],
            "rows_without_latency": [],
            "rows_without_quality": [],
            "unexpected_arms": [],
            "unexpected_datasets": [],
            "issues": [] if ok else ["missing report rows: hotpotqa:baseline_prefill"],
        },
    }


class _GatedV1Engine:
    def generate(self, request) -> BenchmarkGeneration:
        cached = request.arm.uses_cache
        metadata = {
            "prompt_text_mode": "logical",
            "prompt_token_source": "logical",
            "kv_transfer_params_attached": "true" if cached else "false",
            "logical_prompt_tokens": "32",
            "runtime_prompt_tokens": "32",
            "prefix_cache_salt_attached": "true",
            "prefix_cache_salt": f"{request.example.example_id}:{request.arm.arm_id}",
        }
        if cached:
            metadata["request_id"] = request.example.kv_transfer_params[DOCUMENT_KV_REQUEST_ID_PARAM]
        return BenchmarkGeneration(
            output_text="<final_answer>Paris</final_answer>",
            prompt_tokens=32,
            completion_tokens=1,
            ttft_seconds=0.5 if cached else 1.0,
            time_to_completion_seconds=0.7 if cached else 1.2,
            metadata=metadata,
        )


def _gated_v1_record(**options):
    return json.loads(_gated_v1_record_json(**options))


@lru_cache(maxsize=None)
def _gated_v1_record_json(*, suite_id: str, hardware_target: str) -> str:
    identity = ArtifactIdentity(
        method_id="vanilla_prefill",
        method_version="2",
        method_config_digest="1" * 64,
        model_id="qwen3:4b-instruct",
        model_revision="model-revision",
        tokenizer_id="qwen3:4b-instruct",
        tokenizer_revision="tokenizer-revision",
        lora_id="none",
        prompt_template_version=QUALITY_V2_PROMPT_TEMPLATE_VERSION,
        layout_version="v1",
        kv_dtype="float16",
        block_size=16,
        payload_axis_order="layer,kv,token,head,dim",
        key_position_encoding="pre_rope",
        rope_theta=5_000_000.0,
        rope_rotary_dim=128,
        generator_family="transformers",
        generator_version="4.53.0",
    )
    baseline_arm = baseline_prefill_arm()
    cache_arm = method_benchmark_arm(
        identity.method_id,
        arm_id=CACHE_REUSE_ARM,
        method_config_digest=identity.method_config_digest,
    )
    suite = BenchmarkSuite(
        suite_id=suite_id,
        hardware_target=hardware_target,
        examples=tuple(
            BenchmarkExample(
                example_id=f"{dataset}-{index}",
                dataset=dataset,
                documents=(
                    SourceDocument.from_text(
                        document_id=f"{dataset}-document-{index}",
                        text="The answer is Paris.",
                    ),
                ),
                query="What is the answer?",
                expected_answer="Paris",
                kv_transfer_params={
                    DOCUMENT_KV_REQUEST_ID_PARAM: f"{dataset}-cache-request-{index}",
                    DOCUMENT_KV_HANDOFF_JSON_PARAM: f"/tmp/{dataset}-{index}.handoff.json",
                    DOCUMENT_KV_CACHE_METHOD_PARAM: identity.method_id,
                    DOCUMENT_KV_ARTIFACT_ID_PARAM: identity.artifact_id,
                },
            )
            for dataset in SUPPORTED_V1_DATASETS
            for index in range(4)
        ),
        datasets=SUPPORTED_V1_DATASETS,
    )
    result = run_benchmark_suite(
        suite,
        {baseline_arm.arm_id: _GatedV1Engine(), cache_arm.arm_id: _GatedV1Engine()},
        arms=(baseline_arm, cache_arm),
        manifest_context=BenchmarkManifestContext(
            prompt_template_version=identity.prompt_template_version,
            model_revision="model-revision",
            canonical_model_id=identity.model_id,
            tokenizer_id=suite.model_id,
            tokenizer_revision="tokenizer-revision",
            lora_id=identity.lora_id,
            engine_id="test-engine",
            engine_version="1",
            serving_platform="test-serving-platform",
            model_dtype="float16",
            runtime_kv_dtype=identity.runtime_kv_dtype,
            layout_version=identity.layout_version,
            payload_axis_order=identity.payload_axis_order,
            block_size=identity.block_size,
            key_position_encoding=identity.key_position_encoding,
            rope_theta=identity.rope_theta,
            rope_rotary_dim=identity.rope_rotary_dim,
            tensor_parallel_size=identity.tensor_parallel_size,
            pipeline_parallel_size=identity.pipeline_parallel_size,
            hardware_fingerprint="test-hardware",
            runtime_id="test-runtime",
            runtime_version="1",
            storage_identity="test-storage",
            cache_state="cold",
            max_output_tokens=16,
            temperature=0.0,
            stream=True,
            complete_dataset_split=True,
            measurement_scopes=("latency",),
        ),
        evidence_policy="publication",
        prefix_cache_salt_mode="per_request",
    )
    assert result.experiment_manifest is not None
    result = replace(
        result,
        experiment_manifest=replace(
            result.experiment_manifest,
            execution_isolation_mode="separate_process_or_job",
            order_mode="physically_isolated_jobs",
            source_execution_ids=((baseline_arm.arm_id, "a" * 64), (cache_arm.arm_id, "b" * 64)),
        ),
        execution_isolation_mode="separate_process_or_job",
    )
    attestations = tuple(
        CacheStateAttestation(
            request_id=measurement.request_id,
            cache_method=identity.method_id,
            artifact_id=identity.artifact_id,
            source="local_path",
            bytes_read=4096,
            payload_cache_hit=False,
            eviction_requested=True,
            eviction_succeeded=True,
            expected_bytes=4096,
            expected_tokens=1,
            loaded_tokens=1,
        )
        for measurement in result.measurements
        if measurement.arm_id == CACHE_REUSE_ARM
    )
    record = benchmark_run_result_to_record(
        result,
        cache_state_attestations=attestations,
        artifact_identities={identity.artifact_id: identity},
    )
    return json.dumps(record)


def _sglang_live_v1_benchmark_record(*, ok: bool = True):
    datasets = ("biography", "hotpotqa", "musique", "niah")
    arms = ("baseline_prefill", "document_kv_cache")
    repeats = 2
    return {
        "record_type": SGLANG_LIVE_BENCHMARK_RECORD_TYPE,
        "ok": ok,
        "benchmark_id": "sglang-prepared-v1-g6-test",
        "engine": "sglang",
        "model_id": "qwen3:4b-instruct",
        "served_model_name": "qwen3-4b-instruct",
        "hardware_target": "aws-g6-l4",
        "suite": {
            "suite_id": "sglang-prepared-v1-g6-test",
            "scope": SGLANG_LIVE_V1_BENCHMARK_SCOPE,
            "datasets": list(datasets),
            "examples": len(datasets),
            "repeats": repeats,
            "release_v1_suite": True,
        },
        "cache_prompt_text_mode": "logical",
        "live_check_request_mode": "completion",
        "live_check_temperature": 0.0,
        "kv_transfer_params_transport": "custom_params",
        "flushes": [],
        "measurements": [
            _v1_measurement_record(dataset, arm)
            | {
                "example_id": f"{dataset}-1",
                "metadata": {
                    **_v1_measurement_metadata(arm),
                    "repeat_index": str(repeat),
                },
            }
            for dataset in datasets
            for repeat in range(1, repeats + 1)
            for arm in arms
        ],
        "report_rows": [_sglang_live_v1_report_row_record(dataset, arm) for dataset in datasets for arm in arms],
        "comparisons": [
            {
                "dataset": dataset,
                "baseline_arm_id": "baseline_prefill",
                "cache_arm_id": "document_kv_cache",
                "ttft_speedup": 1.0,
                "time_to_completion_speedup": 1.0,
                "exact_match_delta": 0.0,
                "answer_found_delta": 0.0,
            }
            for dataset in datasets
        ],
        "cache_hit_validations": [
            _sglang_live_v1_cache_hit_validation(dataset, repeat)
            for dataset in datasets
            for repeat in range(1, repeats + 1)
        ],
        "issues": [] if ok else ["cache hit validation failed"],
    }


def _sglang_live_v1_report_row_record(dataset: str, arm: str):
    row = _v1_report_row_record(dataset, arm)
    return {
        **row,
        "requests": 2,
        "ttft": {**row["ttft"], "count": 2},
        "time_to_completion": {**row["time_to_completion"], "count": 2},
    }


def _sglang_live_v1_cache_hit_validation(dataset: str, repeat: int):
    return {
        "dataset": dataset,
        "example_id": f"{dataset}-1",
        "arm_id": "document_kv_cache",
        "repeat_index": repeat,
        "ok": True,
        "issue": None,
        "minimum_cached_tokens": 128,
        "cache_request_cached_tokens": 128,
        "cache_request_prompt_tokens": 1024,
        "cache_request_match_reason": "minimum_cached_tokens",
        "cache_request_prefill_index": 0,
        "prefill_token_counts": [
            {
                "cached_tokens": 128,
                "new_tokens": 896,
                "total_prompt_tokens": 1024,
            }
        ],
        "cached_token_counts": [128],
    }


_V1_MEASUREMENT_OUTPUT = "<final_answer>Ada Lovelace</final_answer>"
_V1_MEASUREMENT_QUALITY_SCORES = {
    "biography": {"exact_match": 1.0},
    "hotpotqa": {"exact_match": 1.0, "f1": 1.0},
    "musique": {"answer_em": 1.0, "answer_f1": 1.0},
    "niah": {"accuracy": 1.0},
}


def _v1_measurement_record(dataset: str, arm: str):
    prompt_tokens = 1024 if arm == "baseline_prefill" else 128
    scorer = quality_v2_scorer_registry().get(dataset)
    return {
        "example_id": f"{dataset}-1",
        "dataset": dataset,
        "arm_id": arm,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": 16,
        "ttft_seconds": 1.0,
        "time_to_completion_seconds": 2.0,
        "output_text": _V1_MEASUREMENT_OUTPUT,
        "expected_answer": "Ada Lovelace",
        "exact_match": True,
        "answer_found": True,
        "error": None,
        "metadata": _v1_measurement_metadata(arm),
        "scorer_id": scorer.scorer_id,
        "scorer_version": scorer.version,
        "quality_scores": dict(_V1_MEASUREMENT_QUALITY_SCORES[dataset]),
    }


def _v1_report_row_record(dataset: str, arm: str):
    prompt_tokens = 1024.0 if arm == "baseline_prefill" else 128.0
    return {
        "dataset": dataset,
        "arm_id": arm,
        "requests": 1,
        "errors": 0,
        "prompt_tokens_mean": prompt_tokens,
        "completion_tokens_mean": 16.0,
        "ttft": {"count": 1, "mean": 1.0, "p50": 1.0, "p95": 1.0},
        "time_to_completion": {"count": 1, "mean": 2.0, "p50": 2.0, "p95": 2.0},
        "exact_match_rate": 1.0,
        "answer_found_rate": 1.0,
        "output_tokens_per_second": 16.0,
    }


def _v1_measurement_metadata(arm: str):
    parser_metadata = final_answer_measurement_metadata(
        extract_first_final_answer(_V1_MEASUREMENT_OUTPUT)
    )
    if arm == "baseline_prefill":
        return {
            **parser_metadata,
            "prompt_text_mode": "logical",
            "prompt_token_source": "logical",
            "kv_transfer_params_attached": "false",
            "logical_prompt_tokens": "1024",
            "runtime_prompt_tokens": "1024",
        }
    return {
        **parser_metadata,
        "prompt_text_mode": "runtime",
        "prompt_token_source": "server_usage",
        "kv_transfer_params_attached": "true",
        "request_id": "cachet-benchmark-request",
        "logical_prompt_tokens": "1024",
        "runtime_prompt_tokens": "128",
    }


def _storage_record(*, ok: bool):
    readers = ("memory", "disk", "unity_catalog")
    return {
        "record_type": STORAGE_BENCHMARK_RECORD_TYPE,
        "benchmark_id": "storage-release-smoke",
        "workspace_dir": "/Volumes/catalog/schema/volume/cachet-storage-benchmark/workspace",
        "shard_uri": "/Volumes/catalog/schema/volume/cachet-storage-benchmark/workspace/storage-benchmark.kvpack",
        "chunk_count": 4,
        "chunk_bytes": 1024,
        "repeats": 1,
        "parallelism": 2,
        "align_bytes": 4096,
        "readers": list(readers),
        "uc_volume_root": "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
        "results": [
            {
                "reader_id": reader,
                "total_reads": 4,
                "total_bytes": 4096,
                "parallelism": 2,
                "wall_seconds": 0.01,
                "errors": 0,
                "latency_p50_seconds": 0.001,
                "latency_p95_seconds": 0.002,
                "throughput_bytes_per_second": 1024.0,
                "throughput_mib_per_second": 1024.0 / (1024 * 1024),
            }
            for reader in readers
        ],
        "uc_volume_is_real": True,
        "release_storage_evidence": {
            "ok": ok,
            "required_readers": list(readers),
            "missing_readers": [],
            "readers_with_errors": [],
            "readers_without_latency": [],
            "readers_without_throughput": [],
            "require_real_uc_volume": True,
            "uc_volume_root": "/Volumes/catalog/schema/volume/cachet-storage-benchmark",
            "uc_volume_is_real": True,
            "issues": [] if ok else ["missing storage readers: unity_catalog"],
        },
    }


def _probe_record(backend: ServingBackend):
    layout = layout_for_model("qwen3:4b-instruct")
    profile = serving_environment_profile(backend)
    return engine_kv_connector_probe_result_to_record(
        EngineKVConnectorProbeResult(
            backend=backend,
            request_id=f"{backend.value}-probe",
            total_blocks=1,
            copied_segments=1,
            copied_tokens=1,
            copied_bytes=layout.bytes_per_token,
            bound=True,
            released=True,
            model_id="qwen3:4b-instruct",
            layout_version="qwen3-v1",
            layout=layout,
            payload_mode=PayloadMode.MERGED,
            connector_package=backend.value,
            engine_version=profile.engine_version,
            metadata={
                ENGINE_KV_PROBE_METADATA_SERVING_ENGINE_PACKAGE: profile.engine_package,
                ENGINE_KV_PROBE_METADATA_SERVING_ENGINE_VERSION: profile.engine_version,
                **_runtime_contract_metadata(backend),
            },
        )
    )


def _actions_record(backend: ServingBackend, *, layout=None):
    layout = layout or layout_for_model("qwen3:4b-instruct")
    request_id = f"{backend.value}-probe"
    return engine_kv_connector_actions_to_record(
        EngineKVConnectorActions(
            reservation=EngineKVReservationAction(
                backend=backend,
                request_id=request_id,
                total_blocks=1,
                total_tokens=1,
                estimated_gpu_bytes=layout.bytes_per_token,
                layout=layout,
                adapter_ids=("base",),
            ),
            copies=(
                EngineKVSegmentCopyAction(
                    request_id=request_id,
                    document_id="doc-a",
                    chunk_type="document_chunk",
                    chunk_id="chunk-1",
                    payload_index=None,
                    source_byte_start=0,
                    source_byte_length=layout.bytes_per_token,
                    global_byte_start=0,
                    global_byte_end=layout.bytes_per_token,
                    token_start=0,
                    token_count=1,
                    token_end=1,
                    first_block_index=0,
                    last_block_index_exclusive=1,
                ),
            ),
            bind=EngineKVBindAction(
                request_id=request_id,
                handle_uri=f"engine://{backend.value}/{request_id}",
                cache_method="full_prefix_prefill",
                adapter_ids=("base",),
                metadata={
                    "engine.backend": backend.value,
                    "engine.connector_package": backend.value,
                },
            ),
            release=EngineKVReleaseAction(request_id=request_id),
            reuse_plan=method_spec("full_prefix_prefill").reuse_plan(),
        )
    )


def _launch_config_record(backend: ServingBackend):
    extra = {
        "document_kv.record_type": f"{backend.value}_kv_injection.test_config.v1",
        "document_kv.schema_version": 1,
        "document_kv.backend": backend.value,
        "document_kv.connector_package": backend.value,
        "document_kv.kv_injection_method": "native-kv-import",
        "document_kv.engine_handoff_record_type": ENGINE_ADAPTER_HANDOFF_RECORD_TYPE,
        "document_kv.engine_handoff_schema_version": ENGINE_ADAPTER_HANDOFF_SCHEMA_VERSION,
        "document_kv.requires_native_runtime": True,
    }
    if backend is ServingBackend.VLLM:
        extra["document_kv.provider_factory"] = DEFAULT_VLLM_DOCUMENT_KV_PROVIDER_FACTORY
        return {
            "kv_connector": "DocumentKVConnector",
            "kv_connector_module_path": "document_kv_vllm.document_kv_connector",
            "kv_role": "kv_consumer",
            "kv_connector_extra_config": extra,
        }
    if backend is ServingBackend.SGLANG:
        extra["document_kv.provider_factory"] = DEFAULT_SGLANG_DOCUMENT_KV_PROVIDER_FACTORY
        return {
            "enable_hierarchical_cache": True,
            "hicache_storage_backend": "dynamic",
            "hicache_storage_backend_extra_config": json.dumps(
                {
                    "backend_name": "document_kv",
                    "module_path": "document_kv_sglang.document_kv_backend",
                    "class_name": "DocumentKVHiCacheBackend",
                    **extra,
                },
                sort_keys=True,
            ),
        }
    raise AssertionError(f"unsupported backend {backend}")


def _runtime_contract_metadata(backend: ServingBackend) -> dict[str, str]:
    if backend is ServingBackend.VLLM:
        return {"vllm_kv_injection.runtime_contract": "vllm-kv-connector-v1"}
    if backend is ServingBackend.SGLANG:
        return {"sglang_kv_injection.runtime_contract": "sglang-runtime-cache"}
    raise AssertionError(f"unsupported backend {backend}")


STRICT_V1_DATABRICKS_RUN_STATUS_CASES = (
    ("cachet-vllm-smoke", "cachet-vllm-smoke", "document_kv_vllm_smoke", "v1"),
    (
        "cachet-storage-benchmark",
        "cachet-storage-benchmark",
        "document_kv_storage_benchmark",
        "storage",
    ),
    (
        "cachet-engine-probe",
        "cachet-native-vllm-engine-probe",
        "document_kv_vllm_engine_probe",
        "engine-probe-vllm",
    ),
    (
        "cachet-engine-probe",
        "cachet-native-sglang-engine-probe",
        "document_kv_sglang_engine_probe",
        "engine-probe-sglang",
    ),
)


def _strict_v1_release_bundle_kwargs(
    source_dir: Path,
    *,
    databricks_run_status_jsons: tuple[Path, ...],
    suite_id: str = "v1-suite",
    hardware_target: str = "aws-g6-l4",
):
    artifacts = _write_release_ready_artifacts(
        source_dir,
        suite_id=suite_id,
        hardware_target=hardware_target,
        benchmark_evidence_gate=True,
    )
    package_wheel = _write_wheel(source_dir / "cachet_kv-0.3.0-py3-none-any.whl")
    plan_execution = _write_json(
        source_dir / "plan-execution.json",
        _plan_execution_record(ok=True, suite_id=suite_id, hardware_target=hardware_target),
    )
    pr_evidence = _write_json(source_dir / "pr-evidence.json", _pr_evidence_record(ok=True))
    dependency_freshness = _write_json(
        source_dir / "dependency-freshness.json",
        _dependency_freshness_record(ok=True),
    )
    requirements_matrix = _write_requirements_matrix(source_dir / "v1-requirements-matrix.md")
    github_governance = _write_json(source_dir / "github-governance.json", _github_governance_cli_record(ok=True))
    repository_hygiene = _write_json(source_dir / "repository-hygiene.json", _repository_hygiene_record(ok=True))
    native_probe_factories = _write_json(
        source_dir / "native-probe-factories.json",
        _native_probe_factories_record(supported=True),
    )
    return {
        "v1_benchmark_json": artifacts["v1"],
        "sglang_live_v1_benchmark_jsons": (artifacts["sglang_live_v1"],),
        "storage_benchmark_json": artifacts["storage"],
        "benchmark_evidence_gate_json": artifacts["gate"],
        "engine_probe_jsons": (artifacts["vllm"], artifacts["sglang"]),
        "engine_actions_jsons": (artifacts["vllm_actions"], artifacts["sglang_actions"]),
        "engine_launch_config_jsons": (artifacts["vllm_launch"], artifacts["sglang_launch"]),
        "release_evidence_json": artifacts["evidence"],
        "preflight_json": artifacts["preflight"],
        "plan_execution_jsons": (plan_execution,),
        "databricks_run_status_jsons": databricks_run_status_jsons,
        "package_wheel": package_wheel,
        "pr_evidence_jsons": (pr_evidence,),
        "dependency_freshness_json": dependency_freshness,
        "requirements_matrix_md": requirements_matrix,
        "github_governance_json": github_governance,
        "repository_hygiene_json": repository_hygiene,
        "native_probe_factories_jsons": (native_probe_factories,),
    }


def _strict_v1_databricks_run_status_paths(
    source_dir: Path,
    *,
    omit_purpose: str | None = None,
    wrapped: bool = True,
    node_type_id: str = "g6.8xlarge",
) -> tuple[Path, ...]:
    return tuple(
        _write_json(
            source_dir / f"databricks-run-status-{suffix}.json",
            _strict_v1_databricks_run_status_record(
                purpose=purpose,
                run_name=run_name,
                task_key=task_key,
                wrapped=wrapped,
                node_type_id=node_type_id,
            ),
        )
        for purpose, run_name, task_key, suffix in STRICT_V1_DATABRICKS_RUN_STATUS_CASES
        if purpose != omit_purpose
    )


def _strict_v1_databricks_run_status_record(
    *,
    purpose: str,
    run_name: str,
    task_key: str,
    wrapped: bool,
    node_type_id: str = "g6.8xlarge",
):
    record = _databricks_run_status_record(
        succeeded=True,
        purpose=purpose,
        run_name=run_name,
        task_key=task_key,
        node_type_id=node_type_id,
    )
    if not wrapped:
        return record
    return {"ok": True, "action": "get", "summary": record}


def _write_json(path: Path, record) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    return path


def _write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _write_requirements_matrix(path: Path) -> Path:
    return _write_text(
        path,
        (REPO_ROOT / "docs" / "v1-requirements-matrix.md").read_text(encoding="utf-8"),
    )


def _write_wheel(
    path: Path,
    *,
    metadata_name: str = "cachet-kv",
    metadata_version: str | None = "0.3.0",
    metadata_license_expression: str | None = "Apache-2.0",
    metadata_license_file: str | None = "LICENSE",
    dist_info_prefix: str = "cachet_kv-0.3.0.dist-info",
    include_record: bool = True,
    include_license_file: bool = True,
    include_cachet_init: bool = True,
    include_document_init: bool = True,
    include_cachet_stub: bool = True,
    include_cachet_typed_marker: bool = True,
    include_document_typed_marker: bool = True,
    include_entry_points: bool = True,
    entry_points_payload: bytes | None = None,
    record_lines: tuple[str, ...] | None = None,
    extra_entries: tuple[tuple[str, bytes], ...] = (),
    duplicate_entries: tuple[tuple[str, bytes], ...] = (),
    wheel_metadata_lines: tuple[str, ...] = (
        "Wheel-Version: 1.0",
        "Generator: cachet-kv test fixture",
        "Root-Is-Purelib: true",
        "Tag: py3-none-any",
        "",
    ),
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    metadata_lines = [f"Name: {metadata_name}"]
    if metadata_version is not None:
        metadata_lines.append(f"Version: {metadata_version}")
    if metadata_license_expression is not None:
        metadata_lines.append(f"License-Expression: {metadata_license_expression}")
    if metadata_license_file is not None:
        metadata_lines.append(f"License-File: {metadata_license_file}")
    metadata_lines.append("")
    wheel_payload = "\n".join(wheel_metadata_lines).encode("utf-8")
    metadata_payload = "\n".join(metadata_lines).encode("utf-8")
    package_payload = b""
    wheel_entries = [
        (f"{dist_info_prefix}/WHEEL", wheel_payload),
        (f"{dist_info_prefix}/METADATA", metadata_payload),
    ]
    if include_cachet_init:
        wheel_entries.append(("cachet/__init__.py", package_payload))
    if include_cachet_stub:
        wheel_entries.append(("cachet/__init__.pyi", package_payload))
    if include_document_init:
        wheel_entries.append(("document_kv_cache/__init__.py", package_payload))
    if include_entry_points:
        wheel_entries.append(
            (
                f"{dist_info_prefix}/entry_points.txt",
                entry_points_payload if entry_points_payload is not None else _wheel_entry_points_payload(),
            )
        )
    if include_license_file:
        wheel_entries.append((f"{dist_info_prefix}/licenses/LICENSE", b"Apache License 2.0\n"))
    if include_cachet_typed_marker:
        wheel_entries.append(("cachet/py.typed", b""))
    if include_document_typed_marker:
        wheel_entries.append(("document_kv_cache/py.typed", b""))
    with zipfile.ZipFile(path, "w") as wheel_zip:
        for name, payload in wheel_entries:
            wheel_zip.writestr(name, payload)
        for name, payload in extra_entries:
            wheel_zip.writestr(name, payload)
        for name, payload in duplicate_entries:
            wheel_zip.writestr(name, payload)
        if include_record:
            if record_lines is None:
                record_lines = tuple(_wheel_record_line(name, payload) for name, payload in wheel_entries) + (
                    f"{dist_info_prefix}/RECORD,,",
                )
            wheel_zip.writestr(f"{dist_info_prefix}/RECORD", "\n".join(record_lines))
    return path


def _write_wheel_with_recorded_extra(
    source: Path,
    path: Path,
    *,
    member_name: str,
    payload: bytes,
    external_attr: int | None,
    create_system: int | None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as source_zip:
        record_names = [
            info.filename
            for info in source_zip.infolist()
            if info.filename.endswith(".dist-info/RECORD")
        ]
        assert len(record_names) == 1
        record_name = record_names[0]
        source_entries = [
            (info, source_zip.read(info))
            for info in source_zip.infolist()
            if info.filename != record_name
        ]
    extra_info = zipfile.ZipInfo(member_name)
    if create_system is not None:
        extra_info.create_system = create_system
    if external_attr is not None:
        extra_info.external_attr = external_attr
    with zipfile.ZipFile(path, "w") as wheel_zip:
        for info, content in source_entries:
            wheel_zip.writestr(info, content)
        wheel_zip.writestr(extra_info, payload)
        record_lines = [
            _wheel_record_line(info.filename, content)
            for info, content in source_entries
        ]
        record_lines.append(
            f"{member_name},,"
            if member_name.endswith(".dist-info/RECORD")
            else _wheel_record_line(member_name, payload)
        )
        record_lines.append(f"{record_name},,")
        wheel_zip.writestr(record_name, "\n".join(record_lines))
    return path


def _write_wheel_with_sized_record_self(source: Path, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as source_zip:
        record_names = [
            info.filename
            for info in source_zip.infolist()
            if info.filename.endswith(".dist-info/RECORD")
        ]
        assert len(record_names) == 1
        record_name = record_names[0]
        source_entries = [
            (info, source_zip.read(info))
            for info in source_zip.infolist()
            if info.filename != record_name
        ]
    record_prefix = (
        "\n".join(
            _wheel_record_line(info.filename, content)
            for info, content in source_entries
        )
        + f"\n{record_name},,"
    )
    record_size = len(record_prefix.encode("utf-8"))
    while True:
        record_payload = f"{record_prefix}{record_size}".encode("utf-8")
        next_size = len(record_payload)
        if next_size == record_size:
            break
        record_size = next_size
    with zipfile.ZipFile(path, "w") as wheel_zip:
        for info, content in source_entries:
            wheel_zip.writestr(info, content)
        wheel_zip.writestr(record_name, record_payload)
    return path


def _wheel_entry_points_payload(
    scripts: dict[str, str] | None = None,
) -> bytes:
    script_entries = (
        dict(public_release_bundle.RELEASE_BUNDLE_PACKAGE_CONSOLE_SCRIPTS)
        if scripts is None
        else scripts
    )
    lines = ["[console_scripts]"]
    lines.extend(f"{name}={target}" for name, target in sorted(script_entries.items()))
    lines.append("")
    return "\n".join(lines).encode("utf-8")


def _wheel_record_line(path: str, payload: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode("ascii").rstrip("=")
    return f"{path},sha256={digest},{len(payload)}"


def _pr_evidence_record(*, ok: bool):
    return {
        "record_type": "document_kv.pr_evidence.v2",
        "ok": ok,
        "pull_request_number": 123,
        "pull_request_url": "https://github.com/owner/cachet/pull/123",
        "what_changed": ["release provenance"],
        "why": "release bundles should be auditable",
        "scope": ["release_bundle.py"],
        "verification": ["pytest"],
        "refactor_skill_applied": True,
        "review_model": "example-review-model",
        "review_completed": True,
        "review_findings_resolved": True,
        "review_outcome": "clean",
        "review_summary": "clean" if ok else "",
        "issues": [] if ok else ["missing review summary"],
    }


def _github_governance_cli_record(*, ok: bool):
    summary = {
        "record_type": GITHUB_REPOSITORY_GOVERNANCE_RECORD_TYPE,
        "ok": ok,
        "repository": "owner/cachet",
        "default_branch": "main",
        "branch": "main",
        "private": False,
        "visibility": "public",
        "archived": False,
        "disabled": False,
        "description": "Cachet document KV cache.",
        "homepage": "https://github.com/owner/cachet",
        "topics": ["cachet", "kv-cache"],
        "branch_protection": {
            "enabled": ok,
            "required_status_checks": {
                "strict": ok,
                "contexts": ["Test and build"] if ok else [],
            },
            "required_pull_request_reviews": {
                "dismiss_stale_reviews": ok,
                "require_last_push_approval": ok,
                "required_approving_review_count": 1 if ok else None,
            },
            "required_linear_history": ok,
            "required_conversation_resolution": ok,
            "enforce_admins": ok,
            "allow_force_pushes": False,
            "allow_deletions": False,
        },
        "merge_settings": {
            "allow_squash_merge": ok,
            "allow_rebase_merge": ok,
            "allow_merge_commit": False,
            "allow_auto_merge": ok,
            "delete_branch_on_merge": ok,
        },
        "open_pull_requests": {
            "checked": ok,
            "total_count": 0,
            "allowed_numbers": [],
            "allowed_count": 0,
            "allowed": [],
            "unexpected_count": 0,
            "unexpected": [],
            "truncated": False,
        },
        "issues": [] if ok else ["main branch protection must be enabled"],
    }
    return {"ok": ok, "summary": summary}


def _repository_hygiene_record(*, ok: bool):
    return {
        "record_type": REPOSITORY_HYGIENE_RECORD_TYPE,
        "ok": ok,
        "repository_root": "/workspace/cachet-kv",
        "tracked_path_count": 128,
        "required_gitignore_patterns": list(REQUIRED_GITIGNORE_PATTERNS),
        "missing_gitignore_patterns": [] if ok else [".env"],
        "forbidden_tracked_artifact_patterns": list(FORBIDDEN_TRACKED_ARTIFACT_PATTERNS),
        "forbidden_tracked_paths": [] if ok else ["dist/cachet_kv-0.3.0-py3-none-any.whl"],
        "forbidden_untracked_paths": [],
        "dirty_tracked_paths": [],
        "documentation_checked_directory_paths": [".", "src", "src/document_kv_cache", "tests"],
        "missing_directory_documentation_paths": [],
        "untracked_path_count": 0,
        "issues": [] if ok else ["forbidden generated or secret-like tracked artifacts"],
    }


def _dependency_freshness_record(*, ok: bool):
    return {
        "record_type": DEPENDENCY_FRESHNESS_RECORD_TYPE,
        "ok": ok,
        "pyproject_path": "pyproject.toml",
        "direct_pins": [
            {
                "package": "poetry-core",
                "pinned_version": "2.4.1" if ok else "2.4.0",
                "latest_version": "2.4.1",
                "source": "build-system.requires",
                "current": ok,
            }
        ],
        "runtime_pins": [
            {
                "package": "vllm",
                "pinned_version": "0.30.0",
                "latest_version": "0.30.0",
                "source": "serving_env.vllm",
                "current": True,
                "allowed": True,
                "allow_reason": "",
            },
            {
                "package": "sglang",
                "pinned_version": "0.5.10.post1",
                "latest_version": "0.5.13.post1",
                "source": "serving_env.sglang",
                "current": False,
                "allowed": True,
                "allow_reason": "Pinned to the Databricks-validated SGLang runtime profile.",
            },
        ],
        "transitive_outdated": [
            {
                "package": "protobuf",
                "locked_version": "6.33.6",
                "latest_version": "7.35.1",
                "allowed": True,
                "reason": "databricks-sdk resolves protobuf through a <7.0 dependency constraint.",
            }
        ],
        "issues": [] if ok else ["direct dependency poetry-core pinned to 2.4.0, latest is 2.4.1"],
    }


def _native_probe_factories_record(*, supported: bool = False):
    return {
        "record_type": NATIVE_PROBE_FACTORIES_RECORD_TYPE,
        "factories": [
            _native_probe_factory_record("vllm", VLLM_NATIVE_PROBE_FACTORY, supported=supported),
            _native_probe_factory_record("sglang", SGLANG_NATIVE_PROBE_FACTORY, supported=supported),
        ],
    }


def _native_probe_factory_record(backend: str, factory_path: str, *, supported: bool = False):
    return {
        "backend": backend,
        "factory_path": factory_path,
        "adapter_contract": native_probe_adapter_contract_to_record(),
        "package_name": backend,
        "package_importable": supported,
        "package_version": f"{backend}-test-version" if supported else None,
        "delegate_factory_path": f"tests.native_probe_factories:{backend}_probe_factory" if supported else None,
        "delegate_adapter_contract": native_probe_adapter_contract_to_record() if supported else None,
        "delegate_adapter_contract_valid": supported,
        "delegate_runtime_contract": native_probe_runtime_contract_to_record(backend) if supported else None,
        "delegate_runtime_contract_valid": supported,
        "serving_environment_profile": serving_environment_profile_to_record(
            serving_environment_profile(backend)
        ),
        "supported": supported,
        "reason": (
            f"{backend} native probe factory is available"
            if supported
            else f"{backend} adapter is not installed"
        ),
    }


def _plan_execution_record(
    *,
    ok: bool,
    suite_id: str = "v1-suite",
    hardware_target: str = "aws-g6-l4",
):
    return {
        "record_type": BENCHMARK_PLAN_EXECUTION_RECORD_TYPE,
        "ok": ok,
        "plan_source": {
            "record_type": BENCHMARK_PLAN_SOURCE_RECORD_TYPE,
            "path": "dbfs:/benchmarks/v1-plan.json",
            "driver_path": "/dbfs/benchmarks/v1-plan.json",
            "size_bytes": 512,
            "sha256": "a" * 64,
            "plan_version": "v1",
            "suite_id": suite_id,
            "model_id": "qwen3:4b-instruct",
            "hardware_target": hardware_target,
            "command_count": 9,
            "benchmark_handoff_generation_datasets": ["biography", "hotpotqa", "musique", "niah"],
            "benchmark_handoff_enrichment_datasets": ["biography", "hotpotqa", "musique", "niah"],
        },
        "commands": [
            {
                "name": "generate-biography-handoff-bundles",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoff_bundles"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "enrich-biography-handoffs",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoffs"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "generate-hotpotqa-handoff-bundles",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoff_bundles"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "enrich-hotpotqa-handoffs",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoffs"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "generate-musique-handoff-bundles",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoff_bundles"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "enrich-musique-handoffs",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoffs"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "generate-niah-handoff-bundles",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoff_bundles"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "enrich-niah-handoffs",
                "argv": ["python", "-m", "document_kv_cache.benchmark_handoffs"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            },
            {
                "name": "run-benchmark",
                "argv": ["python", "-m", "document_kv_cache.benchmark_runner"],
                "returncode": 0 if ok else 2,
                "skipped": False,
                "error": None if ok else "failed",
            }
        ],
    }


def _databricks_run_status_cli_record(
    *,
    succeeded: bool,
    purpose: str = DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
    run_name: str = "cachet-v1",
    task_key: str = DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY,
    node_type_id: str = "g6.8xlarge",
):
    return {
        "ok": True,
        "action": "get",
        "summary": _databricks_run_status_record(
            succeeded=succeeded,
            purpose=purpose,
            run_name=run_name,
            task_key=task_key,
            node_type_id=node_type_id,
        ),
    }


def _databricks_run_status_record(
    *,
    succeeded: bool,
    purpose: str = DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
    run_name: str = "cachet-v1",
    task_key: str = DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY,
    node_type_id: str = "g6.8xlarge",
):
    life_cycle_state = "TERMINATED" if succeeded else "RUNNING"
    result_state = "SUCCESS" if succeeded else None
    return {
        "record_type": DATABRICKS_RUN_STATUS_RECORD_TYPE,
        "run_id": 123,
        "run_name": run_name,
        "run_page_url": "https://dbc.example/#job/123",
        "life_cycle_state": life_cycle_state,
        "result_state": result_state,
        "state_message": None,
        "start_time": 1000,
        "end_time": 2000 if succeeded else None,
        "terminal": succeeded,
        "succeeded": succeeded,
        "active_task_key": None if succeeded else task_key,
        "task_count": 1,
        "tasks": [
            {
                "task_key": task_key,
                "run_id": 124,
                "life_cycle_state": life_cycle_state,
                "result_state": result_state,
                "state_message": None,
                "cluster_id": "cluster-123",
                "node_type_id": node_type_id,
                "driver_node_type_id": node_type_id,
                "start_time": 1001,
                "end_time": 2000 if succeeded else None,
                "spark_env_keys": [],
            }
        ],
        "cluster_id": "cluster-123",
        "submit_payload": _databricks_run_submit_payload_record(
            purpose=purpose,
            run_name=run_name,
            task_key=task_key,
            node_type_id=node_type_id,
        ),
    }


def _databricks_run_submit_payload_record(
    *,
    purpose: str = DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
    run_name: str = "cachet-v1",
    task_key: str = DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY,
    node_type_id: str = "g6.8xlarge",
):
    return {
        "record_type": DATABRICKS_RUN_SUBMIT_PAYLOAD_RECORD_TYPE,
        "source_path": "/Volumes/catalog/schema/volume/databricks-run-submit.json",
        "sha256": "a" * 64,
        "run_name": run_name,
        "task_count": 1,
        "task_keys": [task_key],
        "tasks": [
            {
                "task_key": task_key,
                "node_type_id": node_type_id,
                "driver_node_type_id": node_type_id,
                "spark_version": "15.4.x-gpu-ml-scala2.12",
                "spark_env_keys": [],
                "data_security_mode": "SINGLE_USER",
                "num_workers": 0,
                "single_node": True,
                "purpose": purpose,
            }
        ],
        "node_type_ids": [node_type_id],
        "driver_node_type_ids": [node_type_id],
        "hardware_targets": ["aws-g5-a10g" if node_type_id.startswith("g5.") else "aws-g6-l4"],
        "spark_versions": ["15.4.x-gpu-ml-scala2.12"],
        "spark_env_keys": [],
        "data_security_modes": ["SINGLE_USER"],
        "single_node": True,
        "aws_single_node_gpu_type": True,
    }
