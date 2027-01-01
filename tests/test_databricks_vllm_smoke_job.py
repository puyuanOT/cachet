import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from document_kv_cache.databricks_vllm_smoke_job import (
    DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE,
    DEFAULT_DATABRICKS_VLLM_SMOKE_RUN_NAME,
    DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY,
    DatabricksVLLMSmokeJobConfig,
    build_databricks_vllm_smoke_run_submit_payload,
    main,
    write_databricks_vllm_smoke_run_submit_json,
    write_databricks_vllm_smoke_runner_script,
)
from document_kv_cache.vllm_smoke import (
    RELEASE_ATTUNER_GENERATOR_FACTORY,
    RELEASE_KV_PACKET_GENERATOR_FACTORY,
    RELEASE_MAX_MODEL_LEN,
    VLLMReleaseBenchmarkConfig,
    parse_args,
)


WHEEL_URI = "/Volumes/catalog/schema/volume/wheels/cachet_kv-0.3.1-py3-none-any.whl"
SINGLE_USER_NAME = "user@example.com"
REPO_ROOT = Path(__file__).resolve().parents[1]
DATASET_SPECS = tuple(
    f"{dataset}=/Volumes/catalog/schema/volume/v1/{dataset}.jsonl"
    for dataset in ("biography", "hotpotqa", "musique", "niah")
)


def test_build_databricks_vllm_smoke_payload_uses_single_node_gpu_cluster():
    config = DatabricksVLLMSmokeJobConfig(
        benchmark_id="v1-vllm-smoke-001",
        output_dir="/Volumes/catalog/schema/volume/v1-vllm-smoke",
        runner_python_file="dbfs:/benchmarks/run_vllm_smoke.py",
        node_type_id="g6.8xlarge",
        wheel_uri=WHEEL_URI,
        single_user_name=SINGLE_USER_NAME,
        max_tokens=48,
        timeout_seconds=300,
        import_probe_timeout_seconds=90,
        server_start_timeout_seconds=600,
        local_root="/local_disk0",
        server_host="0.0.0.0",
        server_port=8123,
        client_host="127.0.0.1",
        max_model_len=32768,
        max_num_seqs=8,
        gpu_memory_utilization=0.72,
        dataset_specs=DATASET_SPECS,
        custom_tags={"team": "document-kv"},
    )

    payload = build_databricks_vllm_smoke_run_submit_payload(config)
    task = payload["tasks"][0]
    cluster = task["new_cluster"]

    assert payload["run_name"] == DEFAULT_DATABRICKS_VLLM_SMOKE_RUN_NAME
    assert task["task_key"] == DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY
    assert "libraries" not in task
    assert cluster["node_type_id"] == "g6.8xlarge"
    assert cluster["driver_node_type_id"] == "g6.8xlarge"
    assert cluster["data_security_mode"] == "SINGLE_USER"
    assert cluster["single_user_name"] == SINGLE_USER_NAME
    assert cluster["num_workers"] == 0
    assert cluster["custom_tags"]["ResourceClass"] == "SingleNode"
    assert cluster["custom_tags"]["purpose"] == DEFAULT_DATABRICKS_VLLM_SMOKE_PURPOSE
    assert cluster["custom_tags"]["team"] == "document-kv"
    assert task["spark_python_task"] == {
        "python_file": "dbfs:/benchmarks/run_vllm_smoke.py",
        "parameters": [
            "--benchmark-id",
            "v1-vllm-smoke-001",
            "--output-dir",
            "/Volumes/catalog/schema/volume/v1-vllm-smoke",
            "--max-tokens",
            "48",
            "--timeout-seconds",
            "300",
            "--import-probe-timeout-seconds",
            "90",
            "--server-start-timeout-seconds",
            "600",
            "--local-root",
            "/local_disk0",
            "--server-host",
            "0.0.0.0",
            "--server-port",
            "8123",
            "--client-host",
            "127.0.0.1",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "8",
            "--gpu-memory-utilization",
            "0.72",
            "--hardware-target",
            "aws-g6-l4",
            "--benchmark-repeats",
            "1",
            "--dataset",
            DATASET_SPECS[0],
            "--dataset",
            DATASET_SPECS[1],
            "--dataset",
            DATASET_SPECS[2],
            "--dataset",
            DATASET_SPECS[3],
            "--package-wheel-uri",
            WHEEL_URI,
        ],
    }


def test_build_databricks_vllm_smoke_payload_includes_payload_cache_budget():
    config = DatabricksVLLMSmokeJobConfig(
        benchmark_id="v1-vllm-smoke-cache-001",
        output_dir="/Volumes/catalog/schema/volume/v1-vllm-smoke",
        runner_python_file="dbfs:/benchmarks/run_vllm_smoke.py",
        node_type_id="g6.8xlarge",
        single_user_name=SINGLE_USER_NAME,
        benchmark_repeats=3,
        payload_cache_max_bytes=4096,
        dataset_specs=DATASET_SPECS,
    )

    payload = build_databricks_vllm_smoke_run_submit_payload(config)
    parameters = payload["tasks"][0]["spark_python_task"]["parameters"]

    assert parameters[parameters.index("--benchmark-repeats") + 1] == "3"
    assert parameters[parameters.index("--payload-cache-max-bytes") + 1] == "4096"
    assert parameters.index("--benchmark-repeats") < parameters.index("--dataset")
    assert parameters.index("--payload-cache-max-bytes") < parameters.index("--dataset")


def test_databricks_vllm_smoke_config_requires_single_user_name():
    try:
        DatabricksVLLMSmokeJobConfig(
            benchmark_id="v1-vllm-smoke-001",
            output_dir="/Volumes/catalog/schema/volume/v1-vllm-smoke",
            runner_python_file="dbfs:/benchmarks/run_vllm_smoke.py",
        )
    except ValueError as exc:
        assert "single_user_name is required" in str(exc)
    else:
        raise AssertionError("expected SINGLE_USER validation to fail")


def test_databricks_vllm_smoke_config_validates_benchmark_sizing_and_datasets():
    invalid_cases = [
        ({"max_model_len": 0}, "max_model_len must be positive"),
        ({"max_num_seqs": 0}, "max_num_seqs must be positive"),
        ({"gpu_memory_utilization": 0}, "gpu_memory_utilization must be in"),
        ({"gpu_memory_utilization": 1.1}, "gpu_memory_utilization must be in"),
        ({"benchmark_repeats": 0}, "benchmark_repeats must be a positive integer"),
        ({"payload_cache_max_bytes": -1}, "payload_cache_max_bytes must be a non-negative integer"),
        ({"dataset_specs": ("biography=/tmp/biography.jsonl",)}, "dataset specs missing required V1 datasets"),
        (
            {"benchmark_handoff_generator_factory": "document_kv_cache.transformers_generator:build"},
            "requires prepared dataset specs",
        ),
        (
            {"benchmark_handoff_output_dir": "/Volumes/catalog/schema/volume/handoffs"},
            "requires benchmark_handoff_generator_factory",
        ),
        ({"benchmark_handoff_dtype": ""}, "benchmark_handoff_dtype must be non-empty"),
        ({"benchmark_handoff_align_bytes": 0}, "benchmark_handoff_align_bytes must be a positive integer"),
        ({"spark_env_vars": {"BAD-NAME": "value"}}, "valid environment variable name"),
        ({"spark_env_vars": {"DATABRICKS_TOKEN": "redacted"}}, "looks secret-bearing"),
    ]

    for overrides, message in invalid_cases:
        kwargs = {
            "benchmark_id": "v1-vllm-smoke-001",
            "output_dir": "/Volumes/catalog/schema/volume/v1-vllm-smoke",
            "runner_python_file": "dbfs:/benchmarks/run_vllm_smoke.py",
            "single_user_name": SINGLE_USER_NAME,
        }
        kwargs.update(overrides)
        try:
            DatabricksVLLMSmokeJobConfig(**kwargs)
        except ValueError as exc:
            assert message in str(exc)
        else:
            raise AssertionError(f"expected validation to fail for {overrides!r}")


def test_databricks_vllm_smoke_payload_passes_prepared_handoff_generation_flags():
    config = DatabricksVLLMSmokeJobConfig(
        benchmark_id="v1-vllm-prepared-001",
        output_dir="/Volumes/catalog/schema/volume/v1-vllm-prepared",
        runner_python_file="dbfs:/benchmarks/run_vllm_smoke.py",
        single_user_name=SINGLE_USER_NAME,
        dataset_specs=DATASET_SPECS,
        benchmark_handoff_generator_factory=(
            "document_kv_cache.transformers_generator:build_transformers_kv_chunk_generator"
        ),
        benchmark_handoff_output_dir="/Volumes/catalog/schema/volume/v1-vllm-prepared/handoffs",
        benchmark_handoff_dtype="bfloat16",
        benchmark_handoff_align_bytes=1,
        spark_env_vars={
            "CACHET_TRANSFORMERS_DEVICE": "cuda",
            "CACHET_TRANSFORMERS_TORCH_DTYPE": "bfloat16",
            "CACHET_TRANSFORMERS_TRUST_REMOTE_CODE": "true",
        },
    )

    task = build_databricks_vllm_smoke_run_submit_payload(config)["tasks"][0]
    parameters = task["spark_python_task"]["parameters"]

    assert parameters[parameters.index("--benchmark-handoff-generator-factory") + 1] == (
        "document_kv_cache.transformers_generator:build_transformers_kv_chunk_generator"
    )
    assert parameters[parameters.index("--benchmark-handoff-output-dir") + 1] == (
        "/Volumes/catalog/schema/volume/v1-vllm-prepared/handoffs"
    )
    assert parameters[parameters.index("--benchmark-handoff-dtype") + 1] == "bfloat16"
    assert parameters[parameters.index("--benchmark-handoff-align-bytes") + 1] == "1"
    assert task["new_cluster"]["spark_env_vars"] == {
        "CACHET_TRANSFORMERS_DEVICE": "cuda",
        "CACHET_TRANSFORMERS_TORCH_DTYPE": "bfloat16",
        "CACHET_TRANSFORMERS_TRUST_REMOTE_CODE": "true",
    }


@pytest.mark.parametrize(
    ("cold_load_args", "cold_load_options"),
    (
        ((), {}),
        (("--release-cold-load-strategy", "serial"), {"cold_load_strategy": "serial"}),
        (
            ("--release-cold-load-strategy", "parallel", "--release-cold-load-readers", "4"),
            {"cold_load_strategy": "parallel", "cold_load_readers": 4},
        ),
        (("--release-chunk-digest", "blake3"), {"chunk_digest": "blake3"}),
        (
            ("--release-kv-scale-table", "/Volumes/c/s/v/table.f32", "--release-kv-scale-table-sha256", "a" * 64),
            {"kv_scale_table": "/Volumes/c/s/v/table.f32", "kv_scale_table_sha256": "a" * 64},
        ),
    ),
)
def test_main_release_benchmark_parameters_round_trip_through_the_smoke_runner(
    tmp_path,
    cold_load_args,
    cold_load_options,
):
    payload_path = tmp_path / "payload.json"

    exit_code = main(
        [
            "--benchmark-id",
            "v1-vllm-release-001",
            "--output-dir",
            "/Volumes/catalog/schema/volume/v1-vllm-release",
            "--runner-python-file",
            "dbfs:/benchmarks/run_vllm_smoke.py",
            "--single-user-name",
            SINGLE_USER_NAME,
            "--wheel-uri",
            WHEEL_URI,
            *(item for spec in DATASET_SPECS for item in ("--release-raw-dataset", spec)),
            "--release-warmups",
            "2",
            *cold_load_args,
            "--run-timeout-seconds",
            "10800",
            "--output-json",
            str(payload_path),
        ]
    )

    assert exit_code == 0
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    assert payload["timeout_seconds"] == payload["tasks"][0]["timeout_seconds"] == 10800
    assert payload["tasks"][0]["max_retries"] == 0
    parameters = payload["tasks"][0]["spark_python_task"]["parameters"]
    assert parameters[parameters.index("--max-model-len") + 1] == str(RELEASE_MAX_MODEL_LEN)
    assert parameters[parameters.index("--gpu-memory-utilization") + 1] == "0.7"
    assert parameters[parameters.index("--release-limit-per-dataset") + 1] == "54"
    assert "--payload-cache-max-bytes" not in parameters
    assert "--dataset" not in parameters

    smoke_config = parse_args(parameters[: parameters.index("--package-wheel-uri")])

    assert smoke_config.max_model_len == RELEASE_MAX_MODEL_LEN
    assert smoke_config.gpu_memory_utilization == 0.7
    assert smoke_config.release_benchmark == VLLMReleaseBenchmarkConfig(
        raw_dataset_specs=DATASET_SPECS,
        limit_per_dataset=54,
        warmups=2,
        **cold_load_options,
    )


def test_main_kv_packet_release_parameters_round_trip_through_the_smoke_runner(tmp_path):
    payload_path = tmp_path / "payload.json"
    (hotpotqa,) = (spec for spec in DATASET_SPECS if spec.startswith("hotpotqa="))
    adapter = {
        "kv_packet_adapter_path": "/Volumes/catalog/schema/volume/adapters/hotpot_qa/8_8.pt",
        "kv_packet_adapter_sha256": "a" * 64,
        "kv_packet_adapter_source": "KVPacket@abc8d2c:packet_wrapper/qwen_3_4b/hotpot_qa/8_8.pt",
    }

    exit_code = main(
        [
            "--benchmark-id",
            "kv-packet-release-001",
            "--output-dir",
            "/Volumes/catalog/schema/volume/kv-packet-release",
            "--runner-python-file",
            "dbfs:/benchmarks/run_vllm_smoke.py",
            "--single-user-name",
            SINGLE_USER_NAME,
            "--wheel-uri",
            WHEEL_URI,
            "--release-raw-dataset",
            hotpotqa,
            "--release-limit-per-dataset",
            "200",
            "--release-cache-method",
            "kv_packet",
            "--release-method-config-digest",
            "c" * 64,
            *(
                item
                for field_name, value in adapter.items()
                for item in (f"--release-{field_name.replace('_', '-')}", value)
            ),
            "--output-json",
            str(payload_path),
        ]
    )

    assert exit_code == 0
    parameters = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]["spark_python_task"]["parameters"]
    assert parameters[parameters.index("--release-cache-method") + 1] == "kv_packet"
    smoke_config = parse_args(parameters[: parameters.index("--package-wheel-uri")])
    assert smoke_config.release_benchmark == VLLMReleaseBenchmarkConfig(
        raw_dataset_specs=(hotpotqa,),
        cache_method="kv_packet",
        generator_factory=RELEASE_KV_PACKET_GENERATOR_FACTORY,
        limit_per_dataset=200,
        method_config_digest="c" * 64,
        **adapter,
    )


def test_main_attuner_release_parameters_round_trip_through_the_smoke_runner(tmp_path):
    payload_path = tmp_path / "payload.json"
    (musique,) = (spec for spec in DATASET_SPECS if spec.startswith("musique="))
    checkpoint = {"attuner_checkpoint": "/local_disk0/attuner/merged-musique", "attuner_checkpoint_sha256": "e" * 64}

    exit_code = main(
        [
            "--benchmark-id",
            "attuner-release-001",
            "--output-dir",
            "/Volumes/catalog/schema/volume/attuner-release",
            "--runner-python-file",
            "dbfs:/benchmarks/run_vllm_smoke.py",
            "--single-user-name",
            SINGLE_USER_NAME,
            "--wheel-uri",
            WHEEL_URI,
            "--release-raw-dataset",
            musique,
            "--release-cache-method",
            "attuner",
            "--release-method-config-digest",
            "c" * 64,
            *(
                item
                for field_name, value in checkpoint.items()
                for item in (f"--release-{field_name.replace('_', '-')}", value)
            ),
            "--output-json",
            str(payload_path),
        ]
    )

    assert exit_code == 0
    parameters = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]["spark_python_task"]["parameters"]
    smoke_config = parse_args(parameters[: parameters.index("--package-wheel-uri")])
    assert smoke_config.release_benchmark == VLLMReleaseBenchmarkConfig(
        raw_dataset_specs=(musique,),
        cache_method="attuner",
        generator_factory=RELEASE_ATTUNER_GENERATOR_FACTORY,
        method_config_digest="c" * 64,
        **checkpoint,
    )


def test_main_release_concurrency_levels_and_forced_length_round_trip_through_the_smoke_runner(tmp_path, capsys):
    payload_path = tmp_path / "payload.json"
    args = [
        "--benchmark-id",
        "v1-vllm-release-latency",
        "--output-dir",
        "/Volumes/catalog/schema/volume/v1-vllm-release-latency",
        "--runner-python-file",
        "dbfs:/benchmarks/run_vllm_smoke.py",
        "--single-user-name",
        SINGLE_USER_NAME,
        "--wheel-uri",
        WHEEL_URI,
        *(item for spec in DATASET_SPECS for item in ("--release-raw-dataset", spec)),
        "--release-request-parallelism",
        "1,2,4",
        "--release-force-output-length",
        "--release-input-tokens-target",
        "8192",
        "--benchmark-repeats",
        "2",
        "--output-json",
        str(payload_path),
    ]

    assert main(args) != 0
    assert "max_num_seqs must cover the highest release request_parallelism level" in capsys.readouterr().out
    assert main([*args, "--max-num-seqs", "4"]) == 0
    parameters = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]["spark_python_task"]["parameters"]
    smoke_config = parse_args(parameters[: parameters.index("--package-wheel-uri")])

    assert (smoke_config.max_num_seqs, smoke_config.benchmark_repeats) == (4, 2)
    assert smoke_config.release_benchmark == VLLMReleaseBenchmarkConfig(
        raw_dataset_specs=DATASET_SPECS,
        request_parallelism=(1, 2, 4),
        force_output_length=True,
        input_tokens_target=8192,
    )
    assert "--release-payload-residency" not in parameters
    assert main([*args, "--max-num-seqs", "4", "--release-payload-residency", "resident"]) == 0
    parameters = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]["spark_python_task"]["parameters"]
    resident = parse_args(parameters[: parameters.index("--package-wheel-uri")]).release_benchmark
    assert resident is not None and resident.payload_residency == "resident"


def test_databricks_vllm_smoke_config_rejects_release_with_prepared_inputs_or_payload_cache():
    release = VLLMReleaseBenchmarkConfig(raw_dataset_specs=DATASET_SPECS)
    base = {
        "benchmark_id": "v1-vllm-release-001",
        "output_dir": "/Volumes/catalog/schema/volume/v1-vllm-release",
        "runner_python_file": "dbfs:/benchmarks/run_vllm_smoke.py",
        "single_user_name": SINGLE_USER_NAME,
        "release_benchmark": release,
    }

    assert DatabricksVLLMSmokeJobConfig(**base).max_model_len == RELEASE_MAX_MODEL_LEN
    assert DatabricksVLLMSmokeJobConfig(**base).gpu_memory_utilization == 0.70
    smoke = DatabricksVLLMSmokeJobConfig(**{**base, "release_benchmark": None})
    assert (smoke.max_model_len, smoke.gpu_memory_utilization) == (4096, 0.85)
    with pytest.raises(ValueError, match="do not combine"):
        DatabricksVLLMSmokeJobConfig(**base, dataset_specs=DATASET_SPECS)
    with pytest.raises(ValueError, match="payload cache to be disabled"):
        DatabricksVLLMSmokeJobConfig(**base, payload_cache_max_bytes=1024)
    with pytest.raises(ValueError, match="release cache_method must be one of vanilla_prefill, kv_packet"):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=DATASET_SPECS, cache_method="planned_method")
    assert DatabricksVLLMSmokeJobConfig(**base).run_timeout_seconds == 14_400
    with pytest.raises(ValueError, match="run_timeout_seconds must be an integer"):
        DatabricksVLLMSmokeJobConfig(**base, run_timeout_seconds=0)


def test_write_databricks_vllm_smoke_runner_script_imports_smoke_main(tmp_path):
    path = tmp_path / "run_vllm_smoke.py"

    write_databricks_vllm_smoke_runner_script(path)

    runner_text = path.read_text(encoding="utf-8")
    assert "--package-wheel-uri" in runner_text
    assert "DOCUMENT_KV_PACKAGE_INSTALL_SPEC" in runner_text
    assert "pip\", \"install\"" in runner_text
    assert "dbfs:/" in runner_text
    assert "document_kv_cache.vllm_smoke" in runner_text
    assert "if exit_code:" in runner_text


def test_generated_vllm_smoke_runner_installs_wheel_before_forwarding_args(tmp_path):
    runner_path = tmp_path / "run_vllm_smoke.py"
    pip_call_path = tmp_path / "pip-call.json"
    main_args_path = tmp_path / "main-args.json"
    events_path = tmp_path / "events.jsonl"
    package_dir = tmp_path / "document_kv_cache"
    package_dir.mkdir()
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    (package_dir / "vllm_smoke.py").write_text(
        "\n".join(
            [
                "import json",
                "import os",
                "",
                "with open(os.environ['RUNNER_EVENTS_JSONL'], 'a', encoding='utf-8') as handle:",
                "    handle.write(json.dumps({'event': 'vllm_smoke_import'}) + '\\n')",
                "",
                "def main(argv=None):",
                "    with open(os.environ['RUNNER_EVENTS_JSONL'], 'a', encoding='utf-8') as handle:",
                "        handle.write(json.dumps({'event': 'main'}) + '\\n')",
                "    with open(os.environ['MAIN_ARGS_JSON'], 'w', encoding='utf-8') as handle:",
                "        json.dump({",
                "            'argv': argv,",
                "            'package_install_spec': os.environ.get('DOCUMENT_KV_PACKAGE_INSTALL_SPEC'),",
                "        }, handle)",
                "    return 0",
                "",
            ]
        ),
        encoding="utf-8",
    )
    (tmp_path / "sitecustomize.py").write_text(
        "\n".join(
            [
                "import json",
                "import os",
                "import subprocess",
                "",
                "def _capture_check_call(argv):",
                "    with open(os.environ['RUNNER_EVENTS_JSONL'], 'a', encoding='utf-8') as handle:",
                "        handle.write(json.dumps({'event': 'pip_install'}) + '\\n')",
                "    with open(os.environ['PIP_CALL_JSON'], 'w', encoding='utf-8') as handle:",
                "        json.dump(argv, handle)",
                "    return 0",
                "",
                "subprocess.check_call = _capture_check_call",
                "",
            ]
        ),
        encoding="utf-8",
    )

    write_databricks_vllm_smoke_runner_script(runner_path)
    env = {
        **os.environ,
        "PYTHONPATH": str(tmp_path),
        "PIP_CALL_JSON": str(pip_call_path),
        "MAIN_ARGS_JSON": str(main_args_path),
        "RUNNER_EVENTS_JSONL": str(events_path),
    }

    subprocess.run(
        [
            sys.executable,
            str(runner_path),
            "--package-wheel-uri",
            "dbfs:/tmp/cachet/cachet_kv-0.3.1-py3-none-any.whl",
            "--benchmark-id",
            "v1-vllm-smoke-001",
            "--output-dir",
            "/dbfs/tmp/cachet/output",
        ],
        check=True,
        capture_output=True,
        env=env,
        text=True,
    )

    pip_call = json.loads(pip_call_path.read_text(encoding="utf-8"))
    assert Path(pip_call[0]).resolve() == Path(sys.executable).resolve()
    assert pip_call[1:] == [
        "-m",
        "pip",
        "install",
        "/dbfs/tmp/cachet/cachet_kv-0.3.1-py3-none-any.whl",
    ]
    main_payload = json.loads(main_args_path.read_text(encoding="utf-8"))
    assert main_payload == {
        "argv": [
            "--benchmark-id",
            "v1-vllm-smoke-001",
            "--output-dir",
            "/dbfs/tmp/cachet/output",
        ],
        "package_install_spec": "/dbfs/tmp/cachet/cachet_kv-0.3.1-py3-none-any.whl",
    }
    events = [json.loads(line)["event"] for line in events_path.read_text(encoding="utf-8").splitlines()]
    assert events == ["pip_install", "vllm_smoke_import", "main"]


def test_write_databricks_vllm_smoke_run_submit_json_writes_payload(tmp_path):
    path = tmp_path / "payload.json"

    write_databricks_vllm_smoke_run_submit_json(
        DatabricksVLLMSmokeJobConfig(
            benchmark_id="v1-vllm-smoke-001",
            output_dir="/Volumes/catalog/schema/volume/v1-vllm-smoke",
            runner_python_file="dbfs:/benchmarks/run_vllm_smoke.py",
            single_user_name=SINGLE_USER_NAME,
        ),
        path,
    )

    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["tasks"][0]["task_key"] == DEFAULT_DATABRICKS_VLLM_SMOKE_TASK_KEY


def test_main_writes_vllm_smoke_payload_and_runner_script(tmp_path):
    payload_path = tmp_path / "payload.json"
    runner_path = tmp_path / "run_vllm_smoke.py"

    exit_code = main(
        [
            "--benchmark-id",
            "v1-vllm-smoke-001",
            "--output-dir",
            "/Volumes/catalog/schema/volume/v1-vllm-smoke",
            "--runner-python-file",
            "dbfs:/benchmarks/run_vllm_smoke.py",
            "--single-user-name",
            SINGLE_USER_NAME,
            "--wheel-uri",
            WHEEL_URI,
            "--spark-env-var",
            "CACHET_TRANSFORMERS_DEVICE=cuda",
            "--output-json",
            str(payload_path),
            "--runner-script-output",
            str(runner_path),
        ]
    )

    assert exit_code == 0
    task = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]
    assert "libraries" not in task
    assert task["spark_python_task"]["parameters"][-2:] == ["--package-wheel-uri", WHEEL_URI]
    assert task["new_cluster"]["spark_env_vars"] == {"CACHET_TRANSFORMERS_DEVICE": "cuda"}
    assert "vllm_smoke" in runner_path.read_text(encoding="utf-8")


def test_main_derives_vllm_smoke_node_type_from_g5_hardware_target(tmp_path):
    payload_path = tmp_path / "payload.json"

    exit_code = main(
        [
            "--benchmark-id",
            "v1-vllm-smoke-001",
            "--output-dir",
            "/Volumes/catalog/schema/volume/v1-vllm-smoke",
            "--runner-python-file",
            "dbfs:/benchmarks/run_vllm_smoke.py",
            "--hardware-target",
            "aws-g5-a10g",
            "--single-user-name",
            SINGLE_USER_NAME,
            "--output-json",
            str(payload_path),
        ]
    )

    task = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]
    cluster = task["new_cluster"]
    parameters = task["spark_python_task"]["parameters"]
    assert exit_code == 0
    assert cluster["node_type_id"] == "g5.8xlarge"
    assert cluster["driver_node_type_id"] == "g5.8xlarge"
    assert parameters[parameters.index("--hardware-target") + 1] == "aws-g5-a10g"


@pytest.mark.parametrize(
    "node_args",
    [("--hardware-target", "aws-g6e-l40s"), ("--node-type-id", "g6e.8xlarge")],
)
def test_main_maps_the_l40s_hardware_target_and_g6e_node_types_to_each_other(tmp_path, node_args):
    payload_path = tmp_path / "payload.json"

    exit_code = main(
        [
            "--benchmark-id",
            "v1-vllm-smoke-l40s",
            "--output-dir",
            "/Volumes/catalog/schema/volume/v1-vllm-smoke-l40s",
            "--runner-python-file",
            "dbfs:/benchmarks/run_vllm_smoke.py",
            *node_args,
            "--single-user-name",
            SINGLE_USER_NAME,
            "--output-json",
            str(payload_path),
        ]
    )

    task = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]
    parameters = task["spark_python_task"]["parameters"]
    assert exit_code == 0
    assert task["new_cluster"]["node_type_id"] == task["new_cluster"]["driver_node_type_id"] == "g6e.8xlarge"
    assert parameters[parameters.index("--hardware-target") + 1] == "aws-g6e-l40s"


def test_main_preserves_explicit_vllm_smoke_g5_node_type_without_hardware_target(tmp_path):
    payload_path = tmp_path / "payload.json"

    exit_code = main(
        [
            "--benchmark-id",
            "v1-vllm-smoke-001",
            "--output-dir",
            "/Volumes/catalog/schema/volume/v1-vllm-smoke",
            "--runner-python-file",
            "dbfs:/benchmarks/run_vllm_smoke.py",
            "--node-type-id",
            "g5.8xlarge",
            "--single-user-name",
            SINGLE_USER_NAME,
            "--output-json",
            str(payload_path),
        ]
    )

    task = json.loads(payload_path.read_text(encoding="utf-8"))["tasks"][0]
    cluster = task["new_cluster"]
    parameters = task["spark_python_task"]["parameters"]
    assert exit_code == 0
    assert cluster["node_type_id"] == "g5.8xlarge"
    assert cluster["driver_node_type_id"] == "g5.8xlarge"
    assert parameters[parameters.index("--hardware-target") + 1] == "aws-g5-a10g"
