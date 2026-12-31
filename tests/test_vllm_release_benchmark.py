"""CPU end-to-end check of the vLLM release benchmark pipeline.

The plan runs for real (dataset prep, handoff generation, enrichment, one runner
per arm, merge); only vLLM is replaced by a stub OpenAI-compatible server that
writes provider-shaped load telemetry for cache requests.
"""

from __future__ import annotations

import hashlib
import json
import os
import socket
import struct
import sys
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_kv_cache import vllm_smoke
from document_kv_cache._benchmark_cli import merge_isolated_main
from document_kv_cache._hardware_targets import validate_gpu_fingerprint_for_hardware_target
from document_kv_cache import attuner as attuner_module
from document_kv_cache.artifact_identity import ADAPTER_KIND_READER_LORA, AdapterIdentity, ArtifactIdentity, method_config_digest
from document_kv_cache.benchmark_plan import ISOLATED_ARM_COMMAND_PREFIX, ISOLATED_ARM_MERGE_COMMAND, build_v1_benchmark_plan
from document_kv_cache.benchmarks import (
    BASELINE_PREFILL_ARM,
    CACHE_REUSE_ARM,
    DOCUMENT_KV_ARTIFACT_ID_PARAM,
    DOCUMENT_KV_BENCHMARK_REQUEST_ID_PARAM,
    DOCUMENT_KV_CACHE_METHOD_PARAM,
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DOCUMENT_KV_PAYLOAD_URI_PARAM,
    SUPPORTED_V1_DATASETS,
)
from document_kv_cache.benchmark_gates import VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE
from document_kv_cache.benchmark_plan_executor import BenchmarkCommandResult
from document_kv_cache.databricks_vllm_smoke_job import DatabricksVLLMSmokeJobConfig, build_databricks_vllm_smoke_run_submit_payload
from document_kv_cache.methods import method_spec
from document_kv_cache.selective_recompute import selective_recompute_method_config
from document_kv_cache.storage import local_path
from document_kv_cache.release_bundle import _plan_execution_sidecar_issues
from document_kv_cache.release_evidence import _benchmark_evidence_gate_issues, _v1_benchmark_issues
from document_kv_cache.vllm_smoke import (
    VLLMReleaseBenchmarkConfig,
    VLLMSmokeBenchmarkConfig,
    build_release_benchmark_plan_config,
    build_vllm_server_args,
    parse_args,
    release_cold_load_strategy_issues,
    release_generator_env,
    release_server_env,
    require_release_artifact_method_config,
    run_vllm_release_benchmark,
    run_vllm_smoke_benchmark,
)
from vllm_kv_injection.cold_load import (
    COLD_LOAD_READERS_ENV,
    COLD_LOAD_SIDECAR_SUFFIX,
    COLD_LOAD_STRATEGY_ENV,
    LAYER_MAJOR_SUFFIX,
    PARTIAL_LOAD_FRACTION_ENV,
)
from vllm_kv_injection.vllm_native_provider import _page_cache_residency
from vllm_kv_injection.vllm_native_provider_constants import DOCUMENT_KV_RECOMPUTE_RECORD_TYPE


EXAMPLES_PER_DATASET = 4
requires_page_cache_control = pytest.mark.skipif(
    not sys.platform.startswith("linux") or not hasattr(os, "posix_fadvise"),
    reason="page-cache eviction and mincore residency are Linux-only",
)

CHUNK_TOKEN_GENERATOR_MODULE = '''
import hashlib
import os

from document_kv_cache.artifact_identity import AdapterIdentity, TokenContract
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.model_profiles import QWEN3_4B_ROPE_ROTARY_DIM, QWEN3_4B_ROPE_THETA
from document_kv_cache.models import KVCacheKey


class ChunkTokenPreRopeGenerator:
    """One token per chunk keeps real Qwen3-sized payloads small."""

    pre_rope = True
    rope_theta = QWEN3_4B_ROPE_THETA
    rope_rotary_dim = QWEN3_4B_ROPE_ROTARY_DIM
    layout = None

    def __init__(self):
        self.model_revision = os.environ.get("CACHET_TRANSFORMERS_MODEL_REVISION", "unresolved")
        self.tokenizer_revision = os.environ.get("CACHET_TRANSFORMERS_TOKENIZER_REVISION", "unresolved")

    def bind_layout(self, layout):
        self.layout = layout

    def generate(self, *, document, chunk, config, training_artifacts=None):
        token_ids = (len(chunk.text),)
        payload = bytes(len(token_ids) * self.layout.bytes_per_token)
        return PackChunk(
            key=KVCacheKey.for_document(
                model_id=config.model_id,
                lora_id=config.lora_id,
                prompt_template_version=config.prompt_template_version,
                document_id=document.document_id,
                chunk_type=chunk.chunk_type,
                chunk_id=chunk.chunk_id,
                content_hash=hashlib.sha256(payload).hexdigest(),
                artifact_identity=config.artifact_identity_for(self.layout),
                token_contract=TokenContract.from_token_ids(
                    token_ids,
                    tokenizer_id=config.tokenizer_id,
                    tokenizer_revision=config.tokenizer_revision,
                    add_special_tokens=False,
                    prompt_template_version=config.prompt_template_version,
                ),
            ),
            payload=payload,
            token_count=len(token_ids),
            dtype=config.dtype,
            layout_version=config.layout_version,
            storage_layout=config.storage_layout,
        )


def create_generator():
    return ChunkTokenPreRopeGenerator()


class WrappingGenerator(ChunkTokenPreRopeGenerator):
    """Stands in for KV Packet: wraps each document in one placeholder slot on each side."""

    placeholder = "<P>"
    adapter_identity = AdapterIdentity(adapter_sha256="a" * 64, header_slots=1, trailer_slots=1, placeholder_token_id=3, source="stub")
    method_config = {"method": "kv_packet", "stub": True}

    def wrap_text(self, text):
        return f"<P>{text}<P>"


def create_wrapping_generator():
    return WrappingGenerator()
'''

# InfoFlow KV's derived handoffs tokenize each question; one token per word is enough here.
TOKENIZER_MODULE = '''
class AutoTokenizer:
    @classmethod
    def from_pretrained(cls, name, revision=None):
        return lambda text, add_special_tokens: {"input_ids": list(range(1, len(text.split()) + 1))}
'''


class StubVLLMServer:
    """Serve streamed completions and record one cold load per cache request."""

    def __init__(
        self,
        port: int,
        telemetry_jsonl: Path | None,
        *,
        attest: bool = True,
        cold_load: dict | None = None,
    ) -> None:
        self.telemetry_jsonl = telemetry_jsonl
        self.attest = attest
        self.cold_load = cold_load
        self.requests: list[dict] = []
        self.payload_residencies: list[dict] = []
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                return

            def do_GET(self):
                if self.path == "/health":
                    self._send(200, b"")
                elif self.path == "/v1/models":
                    self._send(200, json.dumps({"data": [{"id": vllm_smoke.SERVED_MODEL_NAME}]}).encode())
                else:
                    self._send(404, b"")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                server.requests.append(body)
                params = body.get("kv_transfer_params") or {}
                if params:
                    server.payload_residencies.append(server.payload_residency(params))
                time.sleep(0.004 if not params else 0.001)
                if params and server.telemetry_jsonl is not None:
                    server.record_load(body, params)
                chunks = [
                    {"choices": [{"index": 0, "text": "Final answer: unknown"}]},
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": len(body["prompt"].split()),
                            "completion_tokens": body["max_tokens"] if body.get("ignore_eos") else 3,
                        },
                    },
                ]
                payload = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
                self._send(200, payload.encode(), content_type="text/event-stream")

            def _send(self, status, payload, *, content_type="application/json"):
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        ThreadingHTTPServer.allow_reuse_address = True
        self.httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()

    @staticmethod
    def payload_residency(params: dict) -> dict[str, dict]:
        """Measure the page-cache residency of the payload and its cold-load files as the request arrives."""

        handoff = json.loads(Path(params[DOCUMENT_KV_HANDOFF_JSON_PARAM]).read_text(encoding="utf-8"))
        payload = local_path(params.get(DOCUMENT_KV_PAYLOAD_URI_PARAM) or handoff["payload_source"]["uri"])
        residencies = {}
        for name, path in (
            ("payload", payload),
            ("sidecar", Path(f"{payload}{COLD_LOAD_SIDECAR_SUFFIX}")),
            ("layer_major", Path(f"{payload}{LAYER_MAJOR_SUFFIX}")),
        ):
            if path.is_file():
                with open(path, "rb") as handle:
                    residencies[name] = _page_cache_residency(handle.fileno())
        return residencies

    def record_load(self, body: dict, params: dict) -> None:
        assert self.telemetry_jsonl is not None
        handoff = json.loads(Path(params[DOCUMENT_KV_HANDOFF_JSON_PARAM]).read_text(encoding="utf-8"))
        artifact_id = params.get(DOCUMENT_KV_ARTIFACT_ID_PARAM) or ArtifactIdentity.from_record(
            handoff["handle"]["artifact_identity"]
        ).artifact_id
        tokens = sum(segment["token_count"] for segment in handoff["handle"]["segments"])
        record = {
            "record_type": VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE,
            "request_id": f"cmpl-{body['request_id']}-0",
            "benchmark_request_id": params[DOCUMENT_KV_BENCHMARK_REQUEST_ID_PARAM],
            "success": True,
            **({} if self.cold_load is None else {"cold_load": self.cold_load}),
            "cache_state_attestation": {
                "cache_method": params[DOCUMENT_KV_CACHE_METHOD_PARAM],
                "artifact_id": artifact_id,
                "source": "local_path",
                "bytes_read": tokens * 8,
                "payload_cache_hit": False,
                "eviction_requested": True,
                "eviction_succeeded": True,
                "direct_io": False,
                "expected_bytes": tokens * 8,
                "expected_tokens": tokens,
                "loaded_tokens": tokens,
                "successful_loads": 1,
            },
        }
        with self.telemetry_jsonl.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"record_type": "document_kv_prefetch"}) + "\n")
            if self.attest:
                handle.write(json.dumps(record) + "\n")
            method = params[DOCUMENT_KV_CACHE_METHOD_PARAM]
            if method in ("infoflow_kv", "cacheblend"):
                plan = method_spec(method).reuse_plan()
                recompute = {
                    "record_type": DOCUMENT_KV_RECOMPUTE_RECORD_TYPE, "request_id": record["request_id"], "success": True, "cache_method": method,
                    "token_selector": plan.token_selector.to_record(), "token_recomputer": plan.token_recomputer.to_record(),
                    "context_tokens": 100, "eligible_tokens": 80, "recomputed_tokens": 15,
                }
                handle.write(json.dumps(recompute) + "\n")

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=10)


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _write_raw_datasets(root: Path) -> tuple[str, ...]:
    specs = []
    root.mkdir(parents=True, exist_ok=True)
    for dataset in SUPPORTED_V1_DATASETS:
        path = root / f"{dataset}.jsonl"
        rows = (
            {
                "example_id": f"{dataset}-{index}",
                "query": f"Which city hosts landmark {index}?",
                "expected_answer": f"City{index}",
                "documents": [
                    {
                        "document_id": f"{dataset}-{index}-a",
                        "title": f"Landmark {index}",
                        "text": f"Landmark {index} stands in City{index} near the river.",
                    },
                    {
                        "document_id": f"{dataset}-{index}-b",
                        "title": f"River {index}",
                        "text": f"The river {index} flows past old bridges.",
                    },
                ],
            }
            for index in range(EXAMPLES_PER_DATASET)
        )
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        specs.append(f"{dataset}={path}")
    return tuple(specs)


def _release_config(tmp_path: Path, *, port: int = 8000, **release_options) -> VLLMSmokeBenchmarkConfig:
    return VLLMSmokeBenchmarkConfig(
        benchmark_id="release-e2e",
        output_dir=tmp_path / "output",
        local_root=tmp_path / "local",
        server_port=port,
        max_model_len=vllm_smoke.RELEASE_MAX_MODEL_LEN,
        release_benchmark=VLLMReleaseBenchmarkConfig(
            raw_dataset_specs=_write_raw_datasets(tmp_path / "raw"),
            generator_factory="cachet_release_chunk_generator:create_generator",
            **release_options,
        ),
    )


def _metadata() -> dict[str, object]:
    return {
        "vllm_version_installed": "0.30.0",
        "transformers_version_installed": "5.24.0",
        "document_kv_cache_version_installed": "0.3.1",
        "torch_version_installed": "2.12.1",
    }


def _stub_cold_load_block(env: dict[str, str], chunk_digest: str) -> dict | None:
    """The cold_load block the provider records for each load under ``env``."""

    strategy = env[COLD_LOAD_STRATEGY_ENV]
    if strategy == "serial":
        return None
    readers = env.get(COLD_LOAD_READERS_ENV)
    return {"strategy": strategy, "chunk_digest": chunk_digest, **({} if readers is None else {"readers": int(readers)})}


def _patch_release_runtime(monkeypatch, root: Path, *, attest: bool = True, **release_options):
    (root / "cachet_release_chunk_generator.py").write_text(CHUNK_TOKEN_GENERATOR_MODULE, encoding="utf-8")
    monkeypatch.setenv(
        "PYTHONPATH",
        os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH")))),
    )
    config = _release_config(root, port=_free_port(), **release_options)
    config.venv_python.parent.mkdir(parents=True)
    config.venv_python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
    config.venv_python.chmod(0o755)
    servers: list[tuple[str, StubVLLMServer]] = []
    budget_checks: list[dict[str, Path]] = []

    def start_stub(config, python_executable, log_path, *, telemetry_jsonl=None, served_checkpoint=None):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        argv = build_vllm_server_args(config, python_executable, served_checkpoint=served_checkpoint)
        log_path.write_text(" ".join(argv), encoding="utf-8")
        server = StubVLLMServer(
            config.server_port,
            telemetry_jsonl,
            attest=attest,
            cold_load=_stub_cold_load_block(release_server_env(config.release_benchmark), config.release_benchmark.chunk_digest),
        )
        servers.append((log_path.name, server))
        return server

    monkeypatch.setattr(vllm_smoke, "start_vllm_server", start_stub)
    monkeypatch.setattr(vllm_smoke, "wait_for_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(vllm_smoke, "terminate_process", lambda server: server.stop())
    monkeypatch.setattr(
        vllm_smoke,
        "validate_prompt_token_budget",
        lambda config, dataset_paths, *, record_path: budget_checks.append((dataset_paths, record_path)),
    )
    monkeypatch.setattr(vllm_smoke, "gpu_hardware_fingerprint", lambda: "nvidia:NVIDIA L4, 23034 MiB, 580.00")
    return config, servers, budget_checks


@pytest.fixture(scope="module")
def release_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("release-run")
    with pytest.MonkeyPatch.context() as monkeypatch:
        config, servers, budget_checks = _patch_release_runtime(monkeypatch, root)
        metadata = _metadata()
        results = run_vllm_release_benchmark(config, metadata)
    return SimpleNamespace(
        config=config,
        servers=servers,
        budget_checks=budget_checks,
        metadata=metadata,
        results=results,
    )


@pytest.fixture(scope="module")
def concurrency_release_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("concurrency-release-run")
    with pytest.MonkeyPatch.context() as monkeypatch:
        config, servers, budget_checks = _patch_release_runtime(
            monkeypatch, root, request_parallelism=(1, 2), force_output_length=True
        )
        metadata = _metadata()
        results = run_vllm_release_benchmark(config, metadata)
    return SimpleNamespace(config=config, servers=servers, budget_checks=budget_checks, metadata=metadata, results=results)


@pytest.fixture(scope="module")
def serial_release_run(tmp_path_factory):
    root = tmp_path_factory.mktemp("serial-release-run")
    with pytest.MonkeyPatch.context() as monkeypatch:
        config, servers, _budget_checks = _patch_release_runtime(monkeypatch, root, cold_load_strategy="serial")
        metadata = _metadata()
        results = run_vllm_release_benchmark(config, metadata)
    return SimpleNamespace(config=config, servers=servers, metadata=metadata, results=results)


FURTHER_METHODS = ("attuner", "infoflow_kv", "cacheblend", "kv_packet")


def _attuner_checkpoint(root: Path) -> dict[str, str]:
    root.mkdir(parents=True)
    (root / "config.json").write_text("{}", encoding="utf-8")
    files = attuner_module.checkpoint_file_digests(root)
    adapter = AdapterIdentity(
        kind=ADAPTER_KIND_READER_LORA, adapter_sha256="a" * 64, source="test-adapter", train_config_sha256="b" * 64, rank=8, alpha=16.0,
        target_modules=("q_proj",), layers=(0, 1), base_model_id=vllm_smoke.HF_MODEL_ID, base_model_revision=vllm_smoke.QWEN3_4B_INSTRUCT_HF_REVISION,
        merged_checkpoint_sha256=attuner_module._files_digest(files),
    )
    record = {"record_type": attuner_module.READER_ADAPTER_CHECKPOINT_RECORD_TYPE, "adapter": adapter.to_record(), "files": files}
    (root / attuner_module.READER_ADAPTER_SIDECAR).write_text(json.dumps(record), encoding="utf-8")
    return {
        "cache_method": "attuner", "attuner_checkpoint": str(root), "attuner_checkpoint_sha256": adapter.merged_checkpoint_sha256,
        "method_config_digest": method_config_digest(attuner_module.attuner_method_config(adapter)),
    }


@pytest.fixture(scope="module")
def comparison_release_run(tmp_path_factory):
    """One job that serves full prefill once and five cache methods, at two concurrency levels."""

    root = tmp_path_factory.mktemp("comparison-release-run")
    with pytest.MonkeyPatch.context() as monkeypatch:
        config, servers, budget_checks = _patch_release_runtime(monkeypatch, root, request_parallelism=(1, 2))
        (root / "transformers.py").write_text(TOKENIZER_MODULE, encoding="utf-8")
        stub = "cachet_release_chunk_generator:create_wrapping_generator"
        monkeypatch.setattr(vllm_smoke, "RELEASE_KV_PACKET_GENERATOR_FACTORY", stub)
        monkeypatch.setitem(vllm_smoke.RELEASE_GENERATOR_FACTORIES, "kv_packet", stub)
        arms = (
            _attuner_checkpoint(root / "merged"),
            {"cache_method": "infoflow_kv"},
            {"cache_method": "cacheblend"},
            {"cache_method": "kv_packet", "method_config_digest": method_config_digest({"method": "kv_packet", "stub": True}), **KV_PACKET_ADAPTER},
        )
        further = tuple(VLLMReleaseBenchmarkConfig.further_arm(config.release_benchmark, arm) for arm in arms)
        config = replace(config, further_releases=further)
        metadata = _metadata()
        results = run_vllm_release_benchmark(config, metadata)
    return SimpleNamespace(config=config, servers=servers, budget_checks=budget_checks, metadata=metadata, results=results)


def test_a_comparison_job_gates_every_method_against_one_full_prefill_arm(comparison_release_run):
    run = comparison_release_run
    config, output = run.config, run.config.output_dir
    methods = ("vanilla_prefill", *FURTHER_METHODS)

    assert all(result.ok for result in run.results)
    names = [result.name for result in run.results]
    assert names.count(f"{ISOLATED_ARM_COMMAND_PREFIX}{BASELINE_PREFILL_ARM}") == 2
    assert names.count(f"{ISOLATED_ARM_COMMAND_PREFIX}{CACHE_REUSE_ARM}") == 2 * len(methods)
    datasets = len(SUPPORTED_V1_DATASETS)
    assert sum(name.startswith("prepare-") for name in names) == datasets
    assert sum(name.startswith("generate-") for name in names) == 2 * datasets
    assert sum(name.startswith("derive-") for name in names) == 3 * datasets
    assert [name for name, _server in run.servers] == [
        *(f"vllm-server-{arm}-vanilla_prefill-c{level}.log" for level in (1, 2) for arm in (BASELINE_PREFILL_ARM, CACHE_REUSE_ARM)),
        *(f"vllm-server-{CACHE_REUSE_ARM}-{method}-c{level}.log" for method in FURTHER_METHODS for level in (1, 2)),
    ]
    assert run.metadata["release_passes"] == list(methods)
    for level in (1, 2):
        baselines = set()
        for method in methods:
            record = json.loads((output / f"v1-benchmark-{method}-c{level}.json").read_text(encoding="utf-8"))
            gate = json.loads((output / f"v1-evidence-gate-{method}-c{level}.json").read_text(encoding="utf-8"))
            assert gate["ok"] is True and gate["issues"] == [], method
            assert gate["cold_attested_requests"] == datasets * EXAMPLES_PER_DATASET
            arms = {arm["arm_id"]: arm for arm in record["experiment_manifest"]["arms"]}
            assert set(arms) == {BASELINE_PREFILL_ARM, CACHE_REUSE_ARM} and arms[CACHE_REUSE_ARM]["method_id"] == method
            baselines.add(json.dumps([m for m in record["measurements"] if m["arm_id"] == BASELINE_PREFILL_ARM], sort_keys=True))
        assert len(baselines) == 1


def test_a_comparison_job_generates_vanilla_payloads_once_and_keeps_one_set(comparison_release_run):
    run = comparison_release_run
    config = run.config
    sources = {}
    for name, server in run.servers:
        for body in server.requests:
            if params := body.get("kv_transfer_params"):
                method = params[DOCUMENT_KV_CACHE_METHOD_PARAM]
                assert f"-{method}-c" in name
                sources.setdefault(method, set()).add(Path(params[DOCUMENT_KV_PAYLOAD_URI_PARAM]).parent.parent.name)
                assert ("document_kv.question_token_ids" in params) is (method == "infoflow_kv")
    assert sources == {**{method: {"handoffs-vanilla_prefill"} for method in ("vanilla_prefill", *FURTHER_METHODS[:3])}, "kv_packet": {"handoffs-kv_packet"}}
    assert [path.name for path in config.local_dir.glob("handoffs*")] == ["handoffs-kv_packet"]
    attuner = next(server_log for server_log in config.output_dir.glob("vllm-server-*-attuner-c1.log")).read_text(encoding="utf-8")
    assert f"--model {config.further_releases[0].attuner_checkpoint}" in attuner


def test_a_comparison_job_can_start_with_a_method_that_has_its_own_payloads(tmp_path, monkeypatch):
    config, servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path)
    stub = "cachet_release_chunk_generator:create_wrapping_generator"
    monkeypatch.setattr(vllm_smoke, "RELEASE_KV_PACKET_GENERATOR_FACTORY", stub)
    monkeypatch.setitem(vllm_smoke.RELEASE_GENERATOR_FACTORIES, "kv_packet", stub)
    vanilla = config.release_benchmark
    digest = method_config_digest({"method": "kv_packet", "stub": True})
    packet = VLLMReleaseBenchmarkConfig.further_arm(vanilla, {"cache_method": "kv_packet", "method_config_digest": digest, **KV_PACKET_ADAPTER})
    blend = VLLMReleaseBenchmarkConfig.further_arm(vanilla, {"cache_method": "cacheblend"})

    run_vllm_release_benchmark(replace(config, release_benchmark=packet, further_releases=(vanilla, blend)), _metadata())

    assert [name for name, _server in servers] == [
        f"vllm-server-{BASELINE_PREFILL_ARM}-kv_packet.log",
        *(f"vllm-server-{CACHE_REUSE_ARM}-{method}.log" for method in ("kv_packet", "vanilla_prefill", "cacheblend")),
    ]
    for method in ("kv_packet", "vanilla_prefill", "cacheblend"):
        assert json.loads((config.output_dir / f"v1-evidence-gate-{method}.json").read_text(encoding="utf-8"))["ok"] is True
    assert {path.name for path in config.local_dir.glob("handoffs*")} == {"handoffs-vanilla_prefill", "handoffs-cacheblend"}


def test_a_comparison_job_rejects_methods_it_cannot_share_payloads_or_settings_with(tmp_path):
    config = _release_config(tmp_path)
    first = config.release_benchmark
    blend, packet = (VLLMReleaseBenchmarkConfig.further_arm(first, arm) for arm in (
        {"cache_method": "cacheblend"}, {"cache_method": "kv_packet", "method_config_digest": KV_PACKET_METHOD_CONFIG_DIGEST, **KV_PACKET_ADAPTER}))
    assert replace(config, further_releases=(blend, packet)).further_releases == (blend, packet)
    assert replace(config, release_benchmark=packet, further_releases=(first, blend)).further_releases == (first, blend)
    assert blend.arm_record() == {"cache_method": "cacheblend", "method_config_digest": blend.method_config_digest}
    for release, further, message in (
        (first, (packet, blend), "must follow vanilla_prefill before any method with payloads of its own"),
        (packet, (blend,), "must follow vanilla_prefill before any method with payloads of its own"),
        (first, (blend, blend), "serves each cache method once"),
        (first, (replace(blend, warmups=2),), "differ from the first only in their cache method's fields"),
        (None, (blend,), "need a release_benchmark"),
    ):
        with pytest.raises(ValueError, match=message):
            replace(config, release_benchmark=release, further_releases=further)
    with pytest.raises(ValueError, match="names a cache_method and only"):
        VLLMReleaseBenchmarkConfig.further_arm(first, {"cache_method": "cacheblend", "warmups": 2})


def test_the_databricks_job_carries_further_arms_to_the_runner(tmp_path):
    first = VLLMReleaseBenchmarkConfig(raw_dataset_specs=_write_raw_datasets(tmp_path / "raw"))
    further = tuple(VLLMReleaseBenchmarkConfig.further_arm(first, {"cache_method": method}) for method in ("infoflow_kv", "cacheblend"))
    job = DatabricksVLLMSmokeJobConfig(
        benchmark_id="comparison", output_dir=str(tmp_path / "out"), runner_python_file="dbfs:/runner.py", single_user_name="user@example.com",
        release_benchmark=first, further_releases=further,
    )

    payload = build_databricks_vllm_smoke_run_submit_payload(job)

    parsed = parse_args(payload["tasks"][0]["spark_python_task"]["parameters"])
    assert (parsed.release_benchmark, parsed.further_releases) == (first, further)


def test_a_volume_checkpoint_is_copied_to_local_disk_once(tmp_path, monkeypatch):
    config, copies = _release_config(tmp_path / "run"), []
    release = _attuner_release(config.release_benchmark.raw_dataset_specs, attuner_checkpoint="/Volumes/team/merged")
    monkeypatch.setattr(vllm_smoke.shutil, "copytree", lambda source, target: (copies.append(source), target.mkdir(parents=True)))

    local = vllm_smoke.localized_release(config, release)

    assert Path(local.attuner_checkpoint) == config.local_root / "attuner-checkpoints" / release.attuner_checkpoint_sha256
    assert vllm_smoke.localized_release(config, release) == local and copies == ["/Volumes/team/merged"]
    assert vllm_smoke.localized_release(config, local) is local


def test_release_benchmark_plan_publishes_a_cold_latency_gate_end_to_end(release_run):
    config = release_run.config
    results = release_run.results
    servers = release_run.servers
    budget_checks = release_run.budget_checks
    metadata = release_run.metadata

    assert [result.name for result in results][-3:] == [
        f"{ISOLATED_ARM_COMMAND_PREFIX}{BASELINE_PREFILL_ARM}",
        f"{ISOLATED_ARM_COMMAND_PREFIX}{CACHE_REUSE_ARM}",
        ISOLATED_ARM_MERGE_COMMAND,
    ]
    assert all(result.ok for result in results)
    assert [name for name, _server in servers] == [
        f"vllm-server-{BASELINE_PREFILL_ARM}.log",
        f"vllm-server-{CACHE_REUSE_ARM}.log",
    ]
    assert [list(dataset_paths) for dataset_paths, _record_path in budget_checks] == [
        [dataset] for dataset in vllm_smoke.SMOKE_DATASETS
    ]
    for dataset_paths, record_path in budget_checks:
        (dataset,) = dataset_paths
        assert dataset_paths[dataset] == config.release_prepared_dir / f"{dataset}.jsonl"
        assert record_path == config.release_prompt_token_budget_path(dataset)
    baseline_requests = servers[0][1].requests
    cache_requests = servers[1][1].requests
    assert baseline_requests and not any("kv_transfer_params" in body for body in baseline_requests)
    assert cache_requests and all("kv_transfer_params" in body for body in cache_requests)

    merged = json.loads(config.benchmark_output_path.read_text(encoding="utf-8"))
    gate = json.loads(config.release_evidence_gate_path.read_text(encoding="utf-8"))
    measured_cache_requests = len(SUPPORTED_V1_DATASETS) * EXAMPLES_PER_DATASET
    assert gate == merged["evidence_gate"]
    assert gate["policy"] == "publication"
    assert gate["issues"] == []
    assert gate["ok"] is True
    assert gate["measurement_scopes"] == ["latency"]
    assert gate["checked_cache_requests"] == measured_cache_requests
    assert gate["cold_attested_requests"] == measured_cache_requests
    execution = merged["experiment_manifest"]["execution"]
    assert execution["isolation_mode"] == "separate_process_or_job"
    assert {item["arm_id"] for item in execution["source_execution_ids"]} == {
        BASELINE_PREFILL_ARM,
        CACHE_REUSE_ARM,
    }
    assert merged["experiment_manifest"]["has_unresolved_provenance"] is False
    assert _v1_benchmark_issues(merged) == ()
    assert _benchmark_evidence_gate_issues(merged, gate, method_registry=None) == ()

    plan_execution = json.loads(config.release_plan_execution_path.read_text(encoding="utf-8"))
    assert plan_execution["ok"] is True
    assert plan_execution["plan_source"]["benchmark_handoff_generation_datasets"] == list(SUPPORTED_V1_DATASETS)
    assert _plan_execution_sidecar_issues(
        plan_execution,
        strict_v1_target=True,
        expected_suite_id=merged["suite"]["suite_id"],
        expected_hardware_target=config.hardware_target,
    ) == ()
    assert metadata["release_plan_execution_path"] == str(config.release_plan_execution_path)
    assert (config.output_dir / f"vllm-telemetry-{CACHE_REUSE_ARM}.jsonl").exists()


def test_release_runs_each_concurrency_level_on_fresh_servers_after_one_generation(concurrency_release_run):
    run = concurrency_release_run
    config = run.config
    names = [result.name for result in run.results]
    arm_commands = [
        f"{ISOLATED_ARM_COMMAND_PREFIX}{BASELINE_PREFILL_ARM}",
        f"{ISOLATED_ARM_COMMAND_PREFIX}{CACHE_REUSE_ARM}",
        ISOLATED_ARM_MERGE_COMMAND,
    ]

    assert all(result.ok for result in run.results)
    assert names[-6:] == arm_commands * 2
    assert sum(name.startswith("generate-") for name in names) == len(SUPPORTED_V1_DATASETS)
    assert len(run.budget_checks) == len(SUPPORTED_V1_DATASETS)
    assert [name for name, _server in run.servers] == [
        f"vllm-server-{arm_id}-c{level}.log" for level in (1, 2) for arm_id in (BASELINE_PREFILL_ARM, CACHE_REUSE_ARM)
    ]
    for level in (1, 2):
        suffix = f"-c{level}"
        merged = json.loads(config.release_level_path(config.benchmark_output_path, suffix).read_text(encoding="utf-8"))
        gate = json.loads(config.release_level_path(config.release_evidence_gate_path, suffix).read_text(encoding="utf-8"))
        assert gate["ok"] is True and gate["issues"] == []
        assert gate["cold_attested_requests"] == len(SUPPORTED_V1_DATASETS) * EXAMPLES_PER_DATASET
        assert merged["experiment_manifest"]["execution"]["request_parallelism"] == level
        arm_record = config.output_dir / f"v1-benchmark{suffix}.{CACHE_REUSE_ARM}.json"
        assert json.loads(arm_record.read_text(encoding="utf-8"))["suite"]["interleave_examples"] is True
        assert (config.output_dir / f"vllm-telemetry-{CACHE_REUSE_ARM}{suffix}.jsonl").exists()
        plan = json.loads(config.release_level_path(config.release_plan_path, suffix).read_text(encoding="utf-8"))
        assert plan["experiment"]["interleave_examples"] is True
        argv = {command["name"]: command["argv"] for command in plan["commands"]}
        runner = argv[f"{ISOLATED_ARM_COMMAND_PREFIX}{CACHE_REUSE_ARM}"]
        assert runner[runner.index("--request-parallelism") + 1] == str(level)
        assert "--interleave-examples" in runner
        assert any(name.startswith("generate-") for name in argv) is (level == 1)
        execution = json.loads(config.release_level_path(config.release_plan_execution_path, suffix).read_text(encoding="utf-8"))
        assert execution["ok"] is True
    assert not config.benchmark_output_path.exists()
    assert run.metadata["release_benchmark"]["request_parallelism"] == [1, 2]
    assert [item["request_parallelism"] for item in run.metadata["release_levels"]] == [1, 2]
    assert run.metadata["release_benchmark_output_path"] == run.metadata["release_levels"][0]["benchmark_output_path"]


def test_forced_output_length_sends_ignore_eos_and_gates_every_completion(concurrency_release_run):
    run = concurrency_release_run
    config = run.config

    for _name, server in run.servers:
        assert server.requests
        assert all(body["ignore_eos"] is True and body["max_tokens"] == config.max_tokens for body in server.requests)
    merged = json.loads(config.release_level_path(config.benchmark_output_path, "-c2").read_text(encoding="utf-8"))
    assert {measurement["completion_tokens"] for measurement in merged["measurements"]} == {config.max_tokens}
    assert merged["experiment_manifest"]["decoding"]["settings"] == {"ignore_eos": True}
    assert merged["experiment_manifest"]["decoding"]["max_output_tokens"] == config.max_tokens
    assert run.metadata["release_benchmark"]["force_output_length"] is True


@pytest.mark.parametrize("levels", [(), (0,), (2, 1), (1, 1), (1.5,)])
def test_release_config_rejects_unordered_or_nonpositive_concurrency_levels(tmp_path, levels):
    with pytest.raises(ValueError, match="request_parallelism must be increasing positive integers"):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=_write_raw_datasets(tmp_path), request_parallelism=levels)


def test_release_concurrency_needs_server_sequences_for_its_highest_level(tmp_path):
    with pytest.raises(ValueError, match="max_num_seqs must cover the highest release request_parallelism level"):
        _release_config(tmp_path, request_parallelism=(1, 2, 4))

    config = VLLMSmokeBenchmarkConfig(
        benchmark_id="release-c4",
        output_dir=tmp_path / "output",
        local_root=tmp_path / "local",
        max_num_seqs=4,
        release_benchmark=VLLMReleaseBenchmarkConfig(
            raw_dataset_specs=_write_raw_datasets(tmp_path / "raw"),
            request_parallelism=(1, 2, 4),
        ),
    )
    assert config.release_benchmark.levels == ((1, "-c1"), (2, "-c2"), (4, "-c4"))
    assert config.release_level_path(config.benchmark_output_path, "-c4").name == "v1-benchmark-c4.json"
    assert config.release_telemetry_path(CACHE_REUSE_ARM, "-c4").name == f"vllm-telemetry-{CACHE_REUSE_ARM}-c4.jsonl"


def test_release_plan_config_declares_the_input_target_and_forced_length(tmp_path):
    config = _release_config(tmp_path, input_tokens_target=8192, force_output_length=True)
    release = config.release_benchmark

    plan_config = build_release_benchmark_plan_config(
        config,
        engine_version="0.30.0",
        generator_version="5.24.0",
        package_revisions=("vllm=0.30.0",),
        hardware_fingerprint="nvidia:NVIDIA L4",
        runtime_id="release-e2e:run",
        runtime_version="databricks-runtime-16.4",
        serving_platform="databricks",
    )

    assert plan_config.input_tokens_target == 8192
    assert json.loads(plan_config.baseline_extra_body_json) == {
        "cache_salt": vllm_smoke.BASELINE_PREFIX_CACHE_SALT,
        "ignore_eos": True,
    }
    assert json.loads(plan_config.cache_extra_body_json) == {
        "cache_salt": vllm_smoke.CACHE_PREFIX_CACHE_SALT,
        "ignore_eos": True,
    }
    assert (plan_config.request_parallelism, plan_config.interleave_examples) == (1, False)
    assert plan_config.benchmark_output_json == str(config.benchmark_output_path)
    repeated = replace(config, benchmark_repeats=2)
    assert build_release_benchmark_plan_config(
        repeated,
        engine_version="0.30.0",
        generator_version="5.24.0",
        package_revisions=("vllm=0.30.0",),
        hardware_fingerprint="nvidia:NVIDIA L4",
        runtime_id="release-e2e:run",
        runtime_version="databricks-runtime-16.4",
        serving_platform="databricks",
    ).interleave_examples is True
    assert release.levels == ((1, ""),)
    assert release.to_metadata()["input_tokens_target"] == 8192
    assert "request_parallelism" not in release.to_metadata()
    with pytest.raises(ValueError, match="input_tokens_target must be a positive integer"):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=release.raw_dataset_specs, input_tokens_target=0)


def test_release_resident_payloads_warm_the_page_cache_instead_of_evicting_and_declare_it(tmp_path):
    config = _release_config(tmp_path, payload_residency="resident")
    release = config.release_benchmark

    plan_config = build_release_benchmark_plan_config(
        config,
        engine_version="0.30.0",
        generator_version="5.24.0",
        package_revisions=("vllm=0.30.0",),
        hardware_fingerprint="nvidia:NVIDIA L40S",
        runtime_id="release-e2e:run",
        runtime_version="databricks-runtime-18",
        serving_platform="databricks",
    )
    metadata = release.to_metadata()
    cold = _release_config(tmp_path / "cold").release_benchmark.to_metadata()

    assert (plan_config.evict_page_cache_before_requests, plan_config.warm_page_cache_before_requests) == (False, True)
    assert plan_config.cache_state == "page_cache_resident"
    assert (metadata["cache_state"], metadata["page_cache_eviction"], metadata["payload_residency"]) == (
        "page_cache_resident",
        "none",
        "resident",
    )
    assert (cold["cache_state"], cold["page_cache_eviction"]) == ("cold", "before_each_request")
    assert "payload_residency" not in cold
    with pytest.raises(ValueError, match="payload_residency must be one of cold, resident"):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=release.raw_dataset_specs, payload_residency="warm")


def test_release_plan_has_the_cache_runner_evict_before_each_request(release_run):
    plan = json.loads(release_run.config.release_plan_path.read_text(encoding="utf-8"))
    argv = {command["name"]: command["argv"] for command in plan["commands"]}

    assert plan["experiment"]["evict_page_cache_before_requests"] is True
    for arm_id in (BASELINE_PREFILL_ARM, CACHE_REUSE_ARM):
        assert "--evict-page-cache-before-requests" in argv[f"{ISOLATED_ARM_COMMAND_PREFIX}{arm_id}"]
    assert release_run.metadata["release_benchmark"]["page_cache_eviction"] == "before_each_request"


@requires_page_cache_control
def test_release_cache_payloads_are_out_of_the_page_cache_when_requests_arrive(release_run):
    cache_server = release_run.servers[1][1]
    residencies = [entry["payload"] for entry in cache_server.payload_residencies]

    assert len(residencies) == len(cache_server.requests) > 0
    assert all(item["method"] == "mincore" for item in residencies)
    assert [item["resident_pages"] for item in residencies] == [0] * len(residencies)
    params = cache_server.requests[-1]["kv_transfer_params"]
    handoff = json.loads(Path(params[DOCUMENT_KV_HANDOFF_JSON_PARAM]).read_text(encoding="utf-8"))
    local_path(handoff["payload_source"]["uri"]).read_bytes()
    assert cache_server.payload_residency(params)["payload"]["resident_pages"] > 0


def test_release_builds_the_sidecars_and_layer_major_copies_layerwise_loads(release_run):
    plan = json.loads(release_run.config.release_plan_path.read_text(encoding="utf-8"))
    argv = {command["name"]: command["argv"] for command in plan["commands"]}
    cache_server = release_run.servers[1][1]

    assert plan["benchmark_handoff_payload_chunk_checksums"] is True
    assert plan["benchmark_handoff_cold_load_sidecars"] == "layer_major"
    for dataset in SUPPORTED_V1_DATASETS:
        sidecar_argv = argv[f"build-{dataset}-cold-load-sidecars"]
        summary_json = Path(sidecar_argv[sidecar_argv.index("--summary-json") + 1])
        summary = json.loads(summary_json.read_text(encoding="utf-8"))
        assert "--no-layer-major" not in sidecar_argv
        assert (summary["payloads"], summary["layer_major"]) == (EXAMPLES_PER_DATASET, True)
    for body in cache_server.requests:
        handoff_json = Path(body["kv_transfer_params"][DOCUMENT_KV_HANDOFF_JSON_PARAM])
        assert json.loads(handoff_json.read_text(encoding="utf-8"))["handle"]["payload_chunk_checksum"]
    assert cache_server.payload_residencies
    assert all(set(entry) == {"payload", "sidecar", "layer_major"} for entry in cache_server.payload_residencies)
    assert release_run.metadata["release_benchmark"]["cold_load_strategy"] == "layerwise"
    assert release_run.metadata["release_benchmark"]["cold_load_readers"] == 8


def test_serial_release_records_chunk_checksums_without_building_sidecars(serial_release_run):
    run = serial_release_run
    plan = json.loads(run.config.release_plan_path.read_text(encoding="utf-8"))
    cache_server = run.servers[1][1]

    assert all(result.ok for result in run.results)
    assert plan["benchmark_handoff_payload_chunk_checksums"] is True
    assert plan["benchmark_handoff_cold_load_sidecars"] is None
    assert not any(command["name"].startswith("build-") for command in plan["commands"])
    for body in cache_server.requests:
        handoff_json = Path(body["kv_transfer_params"][DOCUMENT_KV_HANDOFF_JSON_PARAM])
        assert json.loads(handoff_json.read_text(encoding="utf-8"))["handle"]["payload_chunk_checksum"]
    assert cache_server.payload_residencies
    assert all(set(entry) == {"payload"} for entry in cache_server.payload_residencies)
    assert run.metadata["release_benchmark"]["cold_load_strategy"] == "serial"
    assert run.metadata["release_benchmark"]["cold_load_readers"] is None


def test_release_runs_and_gates_one_byte_payloads_with_blake3_digests(tmp_path, monkeypatch):
    table = tmp_path / "table.f32"
    table.write_bytes(struct.pack("<f", 0.5) * (36 * 2 * 8 * 128))
    digest = hashlib.sha256(table.read_bytes()).hexdigest()
    config, servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path, kv_scale_table=str(table), kv_scale_table_sha256=digest)
    metadata = _metadata()
    results = run_vllm_release_benchmark(config, metadata)

    assert all(result.ok for result in results)
    assert json.loads(config.release_evidence_gate_path.read_text(encoding="utf-8"))["ok"] is True
    body = servers[1][1].requests[-1]
    handoff = json.loads(Path(body["kv_transfer_params"][DOCUMENT_KV_HANDOFF_JSON_PARAM]).read_text(encoding="utf-8"))["handle"]
    assert (handoff["layout"]["dtype"], handoff["layout"]["bytes_per_token"]) == ("int8_scaled", 73728)
    assert handoff["artifact_identity"]["layout_version"].endswith(f"+int8:{digest}") and handoff["payload_chunk_checksum"]["chunk_digest"] == "blake3"


@requires_page_cache_control
def test_release_evicts_every_file_a_layerwise_load_reads_before_each_request(release_run):
    entries = release_run.servers[1][1].payload_residencies

    assert entries
    for entry in entries:
        assert {name: item["resident_pages"] for name, item in entry.items()} == {
            "payload": 0,
            "sidecar": 0,
            "layer_major": 0,
        }


def test_release_benchmark_fails_when_a_cache_load_falls_back_from_the_declared_strategy(tmp_path, monkeypatch):
    config, _servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path, cold_load_strategy="layerwise")

    def execute(plan, **_kwargs):
        config.release_evidence_gate_path.parent.mkdir(parents=True, exist_ok=True)
        config.release_evidence_gate_path.write_text(json.dumps({"ok": True}), encoding="utf-8")
        telemetry = config.release_telemetry_path(CACHE_REUSE_ARM)
        telemetry.parent.mkdir(parents=True, exist_ok=True)
        loads = (
            {"request_id": "cmpl-a-0", "cold_load": {"strategy": "layerwise", "readers": 8, "chunk_digest": "blake3"}},
            {"request_id": "cmpl-b-0", "cold_load": {"strategy": "serial", "configured_strategy": "layerwise"}},
        )
        telemetry.write_text(
            "".join(
                json.dumps({"record_type": VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE, "success": True, **load}) + "\n"
                for load in loads
            ),
            encoding="utf-8",
        )
        return [
            BenchmarkCommandResult(name=command["name"], argv=tuple(command["argv"]), returncode=0)
            for command in plan["commands"]
        ]

    monkeypatch.setattr(vllm_smoke, "execute_benchmark_job_plan", execute)

    with pytest.raises(
        RuntimeError,
        match=r"declared the layerwise cold-load strategy, but 1 cache load\(s\) did not use it: cmpl-b-0 loaded with serial",
    ):
        run_vllm_release_benchmark(config, _metadata())


def test_merge_isolated_cli_rejects_release_records_without_cold_attestations(release_run, tmp_path):
    config = release_run.config
    merge_argv = next(
        command["argv"]
        for command in json.loads(config.release_plan_path.read_text(encoding="utf-8"))["commands"]
        if command["name"] == ISOLATED_ARM_MERGE_COMMAND
    )
    arguments = list(merge_argv[merge_argv.index("merge-isolated") + 1 :])
    attestation_index = arguments.index("--cache-state-attestation-json")
    del arguments[attestation_index : attestation_index + 2]
    output_index = arguments.index("--output-json")
    arguments[output_index + 1] = str(tmp_path / "merged.json")
    gate_index = arguments.index("--evidence-gate-output-json")
    arguments[gate_index + 1] = str(tmp_path / "gate.json")

    assert merge_isolated_main(arguments) == 0

    gate = json.loads((tmp_path / "gate.json").read_text(encoding="utf-8"))
    assert gate["ok"] is False
    assert gate["cold_attested_requests"] == 0
    assert any("has no cache-state attestation" in issue for issue in gate["issues"])


def _release_merge_arguments(config, tmp_path: Path, *, telemetry_path: Path) -> list[str]:
    merge_argv = next(
        command["argv"]
        for command in json.loads(config.release_plan_path.read_text(encoding="utf-8"))["commands"]
        if command["name"] == ISOLATED_ARM_MERGE_COMMAND
    )
    arguments = list(merge_argv[merge_argv.index("merge-isolated") + 1 :])
    arguments[arguments.index("--cache-state-attestation-json") + 1] = str(telemetry_path)
    arguments[arguments.index("--output-json") + 1] = str(tmp_path / "merged.json")
    arguments[arguments.index("--evidence-gate-output-json") + 1] = str(tmp_path / "gate.json")
    return arguments


def _load_record_lines(config) -> list[dict]:
    lines = config.release_telemetry_path(CACHE_REUSE_ARM).read_text(encoding="utf-8").splitlines()
    records = [json.loads(line) for line in lines if line.strip()]
    loads = [record for record in records if "cache_state_attestation" in record]
    assert loads
    return loads


@pytest.mark.parametrize(
    ("edit", "issue"),
    (
        ("duplicate", "has duplicate cache-state attestations"),
        ("failed", "must attest exactly one successful load"),
    ),
)
def test_merge_isolated_cli_gates_duplicate_and_failed_telemetry_loads(release_run, tmp_path, edit, issue):
    config = release_run.config
    loads = _load_record_lines(config)
    if edit == "duplicate":
        loads.append(loads[-1])
    else:
        loads[-1]["cache_state_attestation"]["successful_loads"] = 0
    telemetry_path = tmp_path / "telemetry.jsonl"
    telemetry_path.write_text("".join(json.dumps(record) + "\n" for record in loads), encoding="utf-8")

    assert merge_isolated_main(_release_merge_arguments(config, tmp_path, telemetry_path=telemetry_path)) == 0

    gate = json.loads((tmp_path / "gate.json").read_text(encoding="utf-8"))
    assert gate["ok"] is False
    assert any(issue in gate_issue for gate_issue in gate["issues"])


def test_merge_isolated_cli_reports_a_truncated_telemetry_line(release_run, tmp_path, capsys):
    config = release_run.config
    loads = _load_record_lines(config)
    telemetry_path = tmp_path / "telemetry.jsonl"
    complete = "".join(json.dumps(record) + "\n" for record in loads)
    telemetry_path.write_text(complete + json.dumps(loads[0])[:40], encoding="utf-8")

    exit_code = merge_isolated_main(_release_merge_arguments(config, tmp_path, telemetry_path=telemetry_path))

    assert exit_code == 1
    error = json.loads(capsys.readouterr().out)
    assert f"{telemetry_path}:{len(loads) + 1} is not valid JSON" in error["error"]
    assert not (tmp_path / "merged.json").exists()


def test_merge_isolated_cli_sanitizes_the_merged_record_on_request(release_run, tmp_path):
    output_dir = release_run.config.output_dir
    output_json = tmp_path / "sanitized.json"

    exit_code = merge_isolated_main(
        [
            "--record-json",
            str(output_dir / f"v1-benchmark.{BASELINE_PREFILL_ARM}.json"),
            "--record-json",
            str(output_dir / f"v1-benchmark.{CACHE_REUSE_ARM}.json"),
            "--reference-arm-id",
            BASELINE_PREFILL_ARM,
            "--sanitize-evidence",
            "--output-json",
            str(output_json),
        ]
    )

    assert exit_code == 0
    sanitized = json.loads(output_json.read_text(encoding="utf-8"))
    full = json.loads(release_run.config.benchmark_output_path.read_text(encoding="utf-8"))
    assert sanitized["evidence_sanitized"] is True
    assert "evidence_sanitized" not in full
    assert {measurement["expected_answer"] for measurement in sanitized["measurements"]} == {None}
    assert all(measurement["expected_answer"] for measurement in full["measurements"])


def test_merge_isolated_cli_reports_records_from_one_execution_as_an_error(release_run, tmp_path, capsys):
    baseline_record = release_run.config.output_dir / f"v1-benchmark.{BASELINE_PREFILL_ARM}.json"
    output_json = tmp_path / "merged.json"
    assert baseline_record.exists()

    exit_code = merge_isolated_main(
        [
            "--record-json",
            str(baseline_record),
            "--record-json",
            str(baseline_record),
            "--reference-arm-id",
            BASELINE_PREFILL_ARM,
            "--output-json",
            str(output_json),
        ]
    )

    assert exit_code == 1
    error = json.loads(capsys.readouterr().out)
    assert error["ok"] is False
    assert "duplicate arm ids" in error["error"]
    assert not output_json.exists()


def test_release_benchmark_fails_the_run_when_the_gate_fails(tmp_path, monkeypatch):
    config, _servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path, attest=False)

    with pytest.raises(RuntimeError, match="release benchmark evidence gate failed"):
        run_vllm_release_benchmark(config, _metadata())

    plan_execution = json.loads(config.release_plan_execution_path.read_text(encoding="utf-8"))
    assert plan_execution["ok"] is True


def test_gpu_fingerprint_must_match_the_hardware_target():
    validate_gpu_fingerprint_for_hardware_target("nvidia:NVIDIA L4, 23034 MiB, 580.00", "aws-g6-l4")
    validate_gpu_fingerprint_for_hardware_target(
        "nvidia:NVIDIA A10G, 23028 MiB, 580.00;NVIDIA A10G, 23028 MiB, 580.00",
        "aws-g5-a10g",
    )
    validate_gpu_fingerprint_for_hardware_target("nvidia:NVIDIA L40S, 46068 MiB, 580.00", "aws-g6e-l40s")
    for fingerprint, target in (
        ("nvidia:NVIDIA A10G, 23028 MiB, 580.00", "aws-g6-l4"),
        ("nvidia:NVIDIA L4, 23034 MiB, 580.00;NVIDIA A10G, 23028 MiB, 580.00", "aws-g6-l4"),
        ("nvidia:NVIDIA L40S, 46068 MiB, 580.00", "aws-g6-l4"),
        ("nvidia:NVIDIA L4, 23034 MiB, 580.00", "aws-g6e-l40s"),
    ):
        with pytest.raises(ValueError, match="expects NVIDIA"):
            validate_gpu_fingerprint_for_hardware_target(fingerprint, target)
    with pytest.raises(ValueError, match="must describe NVIDIA GPUs"):
        validate_gpu_fingerprint_for_hardware_target("unresolved", "aws-g6-l4")


def test_release_benchmark_refuses_a_node_whose_gpu_does_not_match_the_target(tmp_path, monkeypatch):
    config, servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path)
    monkeypatch.setattr(vllm_smoke, "gpu_hardware_fingerprint", lambda: "nvidia:NVIDIA A10G, 23028 MiB, 580.00")

    with pytest.raises(ValueError, match="'aws-g6-l4' expects NVIDIA L4 GPUs"):
        run_vllm_release_benchmark(config, _metadata())

    assert servers == []
    assert not config.release_plan_path.exists()


def test_release_smoke_run_checks_the_gpu_before_installing_the_runtime(tmp_path, monkeypatch):
    config = _release_config(tmp_path)
    monkeypatch.setattr(vllm_smoke, "gpu_hardware_fingerprint", lambda: "nvidia:NVIDIA A10G, 23028 MiB, 580.00")

    def unexpected_install(*_args, **_kwargs):
        raise AssertionError("runtime install started on a mismatched GPU")

    monkeypatch.setattr(vllm_smoke, "create_venv", unexpected_install)

    with pytest.raises(ValueError, match="'aws-g6-l4' expects NVIDIA L4 GPUs"):
        run_vllm_smoke_benchmark(config)

    assert not config.metadata_path.exists()


def test_release_plan_config_matches_generated_vanilla_artifact_contract(tmp_path):
    config = _release_config(tmp_path)

    plan_config = build_release_benchmark_plan_config(
        config,
        engine_version="0.30.0",
        generator_version="5.24.0",
        package_revisions=("vllm=0.30.0",),
        hardware_fingerprint="nvidia:NVIDIA L4",
        runtime_id="release-e2e:run",
        runtime_version="databricks-runtime-16.4",
        serving_platform="databricks",
    )

    assert plan_config.evidence_policy == "publication"
    assert plan_config.measurement_scopes == ("latency",)
    assert plan_config.cache_state == "cold"
    assert plan_config.prefix_cache_salt_mode == "per_request"
    assert plan_config.isolated_arm_jobs is True
    assert plan_config.evict_page_cache_before_requests is True
    assert plan_config.benchmark_handoff_payload_chunk_checksums is True
    assert plan_config.benchmark_handoff_cold_load_sidecars == "layer_major"
    assert plan_config.benchmark_handoff_cache_method == "vanilla_prefill"
    assert plan_config.benchmark_handoff_segment_per_document is True
    assert plan_config.key_position_encoding == "pre_rope"
    assert plan_config.model_revision == vllm_smoke.QWEN3_4B_INSTRUCT_HF_REVISION
    assert plan_config.tokenizer_revision == plan_config.model_revision
    assert plan_config.cache_state_attestation_jsons == (
        str(config.release_telemetry_path(CACHE_REUSE_ARM)),
    )
    assert all(
        Path(path.handoff_manifest_json).parent == config.release_handoff_dir
        for path in plan_config.dataset_paths
    )


KV_PACKET_METHOD_CONFIG_DIGEST = "c" * 64
KV_PACKET_ADAPTER = {
    "kv_packet_adapter_path": "/Volumes/catalog/schema/volume/adapters/hotpot_qa/8_8.pt",
    "kv_packet_adapter_sha256": "a" * 64,
    "kv_packet_adapter_source": "KVPacket@abc8d2c:packet_wrapper/qwen_3_4b/hotpot_qa/8_8.pt",
}


def _kv_packet_release(raw_dataset_specs: tuple[str, ...], **overrides) -> VLLMReleaseBenchmarkConfig:
    options = {
        "cache_method": "kv_packet",
        "generator_factory": vllm_smoke.RELEASE_KV_PACKET_GENERATOR_FACTORY,
        "method_config_digest": KV_PACKET_METHOD_CONFIG_DIGEST,
        **KV_PACKET_ADAPTER,
        **overrides,
    }
    return VLLMReleaseBenchmarkConfig(raw_dataset_specs=raw_dataset_specs, **options)


def _kv_packet_release_config(tmp_path: Path) -> VLLMSmokeBenchmarkConfig:
    (hotpotqa,) = (spec for spec in _write_raw_datasets(tmp_path / "raw") if spec.startswith("hotpotqa="))
    return VLLMSmokeBenchmarkConfig(
        benchmark_id="release-kv-packet",
        output_dir=tmp_path / "output",
        local_root=tmp_path / "local",
        max_model_len=vllm_smoke.RELEASE_MAX_MODEL_LEN,
        release_benchmark=_kv_packet_release((hotpotqa,), limit_per_dataset=200),
    )


def test_kv_packet_release_plans_one_dataset_with_its_adapter_and_declared_digest(tmp_path):
    config = _kv_packet_release_config(tmp_path)

    plan_config = build_release_benchmark_plan_config(
        config,
        engine_version="0.30.0",
        generator_version="5.12.1",
        package_revisions=("vllm=0.30.0",),
        hardware_fingerprint="nvidia:NVIDIA L4",
        runtime_id="release-kv-packet:run",
        runtime_version="databricks-runtime-16.4",
        serving_platform="databricks",
    )

    assert [path.dataset for path in plan_config.dataset_paths] == ["hotpotqa"]
    assert plan_config.limit_per_dataset == 200
    assert plan_config.benchmark_handoff_cache_method == "kv_packet"
    assert plan_config.benchmark_handoff_generator_factory == vllm_smoke.RELEASE_KV_PACKET_GENERATOR_FACTORY
    cache_arm = json.loads(plan_config.benchmark_arm_specs_json[1])
    assert (cache_arm["arm_id"], cache_arm["cache_method"]) == (CACHE_REUSE_ARM, "kv_packet")
    assert cache_arm["method_config_digest"] == KV_PACKET_METHOD_CONFIG_DIGEST
    env = release_generator_env(config)
    assert env["CACHET_KV_PACKET_ADAPTER_PATH"] == KV_PACKET_ADAPTER["kv_packet_adapter_path"]
    assert env["CACHET_KV_PACKET_ADAPTER_SHA256"] == KV_PACKET_ADAPTER["kv_packet_adapter_sha256"]
    assert env["CACHET_KV_PACKET_ADAPTER_SOURCE"] == KV_PACKET_ADAPTER["kv_packet_adapter_source"]
    metadata = config.release_benchmark.to_metadata()
    assert metadata["method_config_digest"] == KV_PACKET_METHOD_CONFIG_DIGEST
    assert metadata["kv_packet_adapter"] == {
        "path": KV_PACKET_ADAPTER["kv_packet_adapter_path"],
        "sha256": KV_PACKET_ADAPTER["kv_packet_adapter_sha256"],
        "source": KV_PACKET_ADAPTER["kv_packet_adapter_source"],
    }
    assert "CACHET_KV_PACKET_ADAPTER_PATH" not in release_generator_env(_release_config(tmp_path / "vanilla"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"method_config_digest": ""}, "kv_packet requires the method_config_digest"),
        ({"method_config_digest": "C" * 64}, "method_config_digest must be a SHA-256 hex digest"),
        ({"generator_factory": vllm_smoke.RELEASE_GENERATOR_FACTORY}, "kv_packet generates with"),
        ({"kv_packet_adapter_path": ""}, "kv_packet requires kv_packet_adapter_path"),
        ({"kv_packet_adapter_source": " "}, "kv_packet requires kv_packet_adapter_source"),
        ({"kv_packet_adapter_sha256": "a" * 63}, "kv_packet_adapter_sha256 must be a SHA-256 hex digest"),
    ),
)
def test_kv_packet_release_requires_its_adapter_and_method_config(tmp_path, overrides, message):
    specs = _write_raw_datasets(tmp_path / "raw")
    with pytest.raises(ValueError, match=message):
        _kv_packet_release(specs, **overrides)


ATTUNER_CHECKPOINT = {
    "attuner_checkpoint": "/local_disk0/attuner/merged-hotpotqa",
    "attuner_checkpoint_sha256": "e" * 64,
}


def _attuner_release(raw_dataset_specs: tuple[str, ...], **overrides) -> VLLMReleaseBenchmarkConfig:
    options = {
        "cache_method": "attuner",
        "generator_factory": vllm_smoke.RELEASE_ATTUNER_GENERATOR_FACTORY,
        "method_config_digest": KV_PACKET_METHOD_CONFIG_DIGEST,
        **ATTUNER_CHECKPOINT,
        **overrides,
    }
    return VLLMReleaseBenchmarkConfig(raw_dataset_specs=raw_dataset_specs, **options)


def test_attuner_release_serves_its_merged_checkpoint_to_the_cache_arm_only(tmp_path):
    (hotpotqa,) = (spec for spec in _write_raw_datasets(tmp_path / "raw") if spec.startswith("hotpotqa="))
    config = VLLMSmokeBenchmarkConfig(
        benchmark_id="release-attuner",
        output_dir=tmp_path / "output",
        local_root=tmp_path / "local",
        max_model_len=vllm_smoke.RELEASE_MAX_MODEL_LEN,
        release_benchmark=_attuner_release((hotpotqa,)),
    )

    env = release_generator_env(config)
    assert env["CACHET_ATTUNER_CHECKPOINT"] == ATTUNER_CHECKPOINT["attuner_checkpoint"]
    assert env["CACHET_ATTUNER_CHECKPOINT_SHA256"] == ATTUNER_CHECKPOINT["attuner_checkpoint_sha256"]
    assert env["CACHET_TRANSFORMERS_MODEL_ID"] == vllm_smoke.HF_MODEL_ID
    assert config.release_benchmark.to_metadata()["attuner_checkpoint"] == {
        "path": ATTUNER_CHECKPOINT["attuner_checkpoint"],
        "merged_checkpoint_sha256": ATTUNER_CHECKPOINT["attuner_checkpoint_sha256"],
    }
    served = vllm_smoke.release_served_checkpoint(config, CACHE_REUSE_ARM)
    assert served == ATTUNER_CHECKPOINT["attuner_checkpoint"]
    assert vllm_smoke.release_served_checkpoint(config, BASELINE_PREFILL_ARM) is None
    assert vllm_smoke.release_served_checkpoint(_release_config(tmp_path / "vanilla"), CACHE_REUSE_ARM) is None

    cache_args = build_vllm_server_args(config, config.venv_python, served_checkpoint=served)
    baseline_args = build_vllm_server_args(config, config.venv_python)
    assert cache_args[cache_args.index("--model") + 1] == served
    assert "--revision" not in cache_args and "--tokenizer-revision" not in cache_args
    assert cache_args[cache_args.index("--served-model-name") + 1] == vllm_smoke.SERVED_MODEL_NAME
    assert cache_args[cache_args.index("--block-size") + 1] == "16"
    assert baseline_args[baseline_args.index("--model") + 1] == vllm_smoke.HF_MODEL_ID
    assert baseline_args[baseline_args.index("--revision") + 1] == vllm_smoke.QWEN3_4B_INSTRUCT_HF_REVISION


def test_attuner_release_verifies_the_checkpoint_before_its_cache_server_starts(tmp_path, monkeypatch):
    (hotpotqa,) = (spec for spec in _write_raw_datasets(tmp_path / "raw") if spec.startswith("hotpotqa="))
    config = VLLMSmokeBenchmarkConfig(
        benchmark_id="release-attuner",
        output_dir=tmp_path / "output",
        local_root=tmp_path / "local",
        max_model_len=vllm_smoke.RELEASE_MAX_MODEL_LEN,
        release_benchmark=_attuner_release((hotpotqa,)),
    )
    verified, started = [], []
    monkeypatch.setattr(vllm_smoke, "wait_for_port_release", lambda config: None)
    monkeypatch.setattr(
        vllm_smoke,
        "verify_reader_adapter_checkpoint",
        lambda path, *, expected_sha256: verified.append((path, expected_sha256)),
    )
    monkeypatch.setattr(
        vllm_smoke,
        "start_vllm_server",
        lambda config, python, log_path, *, telemetry_jsonl=None, served_checkpoint=None: started.append(served_checkpoint),
    )
    monkeypatch.setattr(vllm_smoke, "wait_for_server", lambda *args, **kwargs: None)
    monkeypatch.setattr(vllm_smoke, "terminate_process", lambda server: None)
    context = vllm_smoke.release_command_context(config)

    for arm in (BASELINE_PREFILL_ARM, CACHE_REUSE_ARM):
        with context(f"{ISOLATED_ARM_COMMAND_PREFIX}{arm}"):
            pass

    assert started == [None, ATTUNER_CHECKPOINT["attuner_checkpoint"]]
    assert verified == [(ATTUNER_CHECKPOINT["attuner_checkpoint"], ATTUNER_CHECKPOINT["attuner_checkpoint_sha256"])]


@pytest.mark.parametrize(
    ("overrides", "message"),
    (
        ({"method_config_digest": ""}, "attuner requires the method_config_digest"),
        ({"generator_factory": vllm_smoke.RELEASE_GENERATOR_FACTORY}, "attuner generates with"),
        ({"attuner_checkpoint": ""}, "attuner requires attuner_checkpoint"),
        ({"attuner_checkpoint_sha256": "E" * 64}, "attuner_checkpoint_sha256 must be a SHA-256 hex digest"),
        ({**KV_PACKET_ADAPTER}, "attuner takes no KV Packet adapter"),
    ),
)
def test_attuner_release_requires_its_checkpoint_and_method_config(tmp_path, overrides, message):
    specs = _write_raw_datasets(tmp_path / "raw")
    with pytest.raises(ValueError, match=message):
        _attuner_release(specs, **overrides)


def _selective_release(raw_dataset_specs: tuple[str, ...], method: str, **overrides) -> VLLMReleaseBenchmarkConfig:
    factory = f"document_kv_cache.selective_recompute:build_{method}_chunk_generator"
    return VLLMReleaseBenchmarkConfig(
        raw_dataset_specs=raw_dataset_specs, **{"cache_method": method, "generator_factory": factory, **overrides}
    )


@pytest.mark.parametrize("method", ("infoflow_kv", "cacheblend"))
def test_selective_releases_fill_in_their_fixed_configuration(tmp_path, method):
    specs = _write_raw_datasets(tmp_path / "raw")
    digest = method_config_digest(selective_recompute_method_config(method))

    release = _selective_release(specs, method)

    assert release.method_config_digest == digest
    assert _selective_release(specs, method, method_config_digest=digest) == release
    assert vllm_smoke.release_cache_arm(release).method_config_digest == digest
    with pytest.raises(ValueError, match=f"{method} artifacts carry method_config_digest {digest}"):
        _selective_release(specs, method, method_config_digest="d" * 64)
    with pytest.raises(ValueError, match=f"{method} generates with"):
        _selective_release(specs, method, generator_factory=vllm_smoke.RELEASE_GENERATOR_FACTORY)
    with pytest.raises(ValueError, match=f"{method} takes no KV Packet adapter"):
        _selective_release(specs, method, **KV_PACKET_ADAPTER)
    arguments = ["--benchmark-id", "b", "--output-dir", str(tmp_path / "out"), "--release-cache-method", method]
    arguments += [part for spec in specs for part in ("--release-raw-dataset", spec)]
    assert parse_args(arguments).release_benchmark == release


def _recompute_telemetry(path: Path, *, method: str = "infoflow_kv", loads: int = 1, recomputes: int = 1, **overrides) -> Path:
    plan = method_spec(method).reuse_plan()
    load = {"record_type": VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE, "request_id": "r1", "success": True}
    recompute = {
        "record_type": DOCUMENT_KV_RECOMPUTE_RECORD_TYPE, "request_id": "r1", "success": True, "cache_method": method,
        "token_selector": plan.token_selector.to_record(), "token_recomputer": plan.token_recomputer.to_record(),
        "context_tokens": 8000, "eligible_tokens": 7000, "recomputed_tokens": 1200, **overrides,
    }
    path.write_text("".join(json.dumps(record) + "\n" for record in [load] * loads + [recompute] * recomputes), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    ("telemetry", "issue"),
    (
        ({}, None),
        ({"loads": 2, "recomputes": 2}, None),
        ({"eligible_tokens": 0, "recomputed_tokens": 0}, None),
        ({"recomputes": 0}, "r1 loaded 1 time(s) but recomputed 0"),
        ({"success": False}, "r1 loaded 1 time(s) but recomputed 0"),
        ({"loads": 0}, "no cache request was loaded"),
        ({"recomputed_tokens": 1199}, "r1 recomputed 1199 tokens, not 1200"),
        ({"method": "cacheblend"}, "r1 recomputed with another method's selection"),
    ),
)
def test_a_selective_release_requires_one_recomputation_for_each_load(tmp_path, telemetry, issue):
    release = _selective_release(_write_raw_datasets(tmp_path / "raw"), "infoflow_kv")

    issues = vllm_smoke.release_recompute_issues(release, _recompute_telemetry(tmp_path / "telemetry.jsonl", **telemetry))

    assert (issues == []) if issue is None else (issue in issues)
    vanilla = VLLMReleaseBenchmarkConfig(raw_dataset_specs=release.raw_dataset_specs)
    assert vllm_smoke.release_recompute_issues(vanilla, tmp_path / "telemetry.jsonl") == []


def test_a_selective_release_fails_when_its_requests_are_not_recomputed(tmp_path, monkeypatch):
    config, _servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path)
    selective = replace(config.release_benchmark, **{"cache_method": "infoflow_kv", "generator_factory": vllm_smoke.RELEASE_GENERATOR_FACTORIES["infoflow_kv"]})
    level = vllm_smoke._ReleaseLevel.of(config, 1, "")
    level.evidence_gate_path.parent.mkdir(parents=True, exist_ok=True)
    level.evidence_gate_path.write_text(json.dumps({"ok": True}), encoding="utf-8")
    telemetry = config.release_telemetry_path(CACHE_REUSE_ARM)
    telemetry.parent.mkdir(parents=True, exist_ok=True)
    _recompute_telemetry(telemetry, recomputes=0)
    monkeypatch.setattr(vllm_smoke, "release_cold_load_strategy_issues", lambda *_: [])

    with pytest.raises(RuntimeError, match="serves infoflow_kv, but 1 cache request"):
        vllm_smoke._require_release_level_passed(selective, config, (), level)


def test_vanilla_release_takes_no_kv_packet_adapter_and_any_subset_of_datasets(tmp_path):
    specs = _write_raw_datasets(tmp_path / "raw")
    with pytest.raises(ValueError, match="vanilla_prefill takes no KV Packet adapter"):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs, **KV_PACKET_ADAPTER)
    with pytest.raises(ValueError, match="vanilla_prefill serves no Attuner checkpoint"):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs, **ATTUNER_CHECKPOINT)
    assert VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs[1:2]).raw_dataset_specs == specs[1:2]
    with pytest.raises(ValueError, match="at least one V1 dataset"):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=())


def test_release_checks_each_datasets_artifact_method_config_after_generation(tmp_path):
    config = _kv_packet_release_config(tmp_path)
    identity = config.release_handoff_dir / "hotpotqa-artifact-identity.json"
    identity.parent.mkdir(parents=True)

    require_release_artifact_method_config(config, "hotpotqa")
    identity.write_text(json.dumps({"method_config_digest": KV_PACKET_METHOD_CONFIG_DIGEST}), encoding="utf-8")
    require_release_artifact_method_config(config, "hotpotqa")
    identity.write_text(json.dumps({"method_config_digest": "d" * 64}), encoding="utf-8")
    with pytest.raises(ValueError, match=f"carry method_config_digest '{'d' * 64}', but the release kv_packet arm"):
        require_release_artifact_method_config(config, "hotpotqa")


def test_release_stops_after_generation_when_artifacts_miss_the_declared_method_config(tmp_path, monkeypatch):
    config, servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path, method_config_digest="d" * 64)

    with pytest.raises(RuntimeError, match="'generate-biography-handoff-bundles' failed: .*method_config_digest"):
        run_vllm_release_benchmark(config, _metadata())

    assert servers == []
    assert (config.release_handoff_dir / "biography-artifact-identity.json").is_file()


def test_release_server_args_pin_revision_and_block_size(tmp_path):
    config = _release_config(tmp_path)

    args = build_vllm_server_args(
        config,
        config.venv_python,
        telemetry_jsonl=config.release_telemetry_path(CACHE_REUSE_ARM),
    )

    assert args[args.index("--revision") + 1] == vllm_smoke.QWEN3_4B_INSTRUCT_HF_REVISION
    assert args[args.index("--tokenizer-revision") + 1] == vllm_smoke.QWEN3_4B_INSTRUCT_HF_REVISION
    assert args[args.index("--block-size") + 1] == "16"
    assert args[args.index("--max-model-len") + 1] == str(vllm_smoke.RELEASE_MAX_MODEL_LEN)
    transfer_config = json.loads(args[args.index("--kv-transfer-config") + 1])
    assert str(config.release_telemetry_path(CACHE_REUSE_ARM)) in json.dumps(transfer_config)


def test_release_server_pins_the_provider_settings_over_the_job_environment(tmp_path, monkeypatch):
    config = _release_config(tmp_path)
    launched = {}

    class FakePopen:
        def __init__(self, argv, **kwargs):
            launched.update(kwargs)

    monkeypatch.setattr(vllm_smoke.subprocess, "Popen", FakePopen)
    monkeypatch.setenv(vllm_smoke.DOCUMENT_KV_EVICT_PAGE_CACHE_ENV, "1")
    monkeypatch.setenv(COLD_LOAD_STRATEGY_ENV, "parallel")
    monkeypatch.setenv(COLD_LOAD_READERS_ENV, "2")
    monkeypatch.setenv(PARTIAL_LOAD_FRACTION_ENV, "0.5")

    vllm_smoke.start_vllm_server(config, config.venv_python, tmp_path / "server.log")

    assert launched["env"][vllm_smoke.DOCUMENT_KV_EVICT_PAGE_CACHE_ENV] == "external"
    assert launched["env"][COLD_LOAD_STRATEGY_ENV] == "layerwise"
    assert launched["env"][COLD_LOAD_READERS_ENV] == "8"
    assert launched["env"][PARTIAL_LOAD_FRACTION_ENV] == "1"
    assert launched["start_new_session"] is True


@pytest.mark.parametrize(
    ("strategy", "readers", "sidecars", "effective_readers"),
    (
        ("serial", None, None, None),
        ("split", None, None, None),
        ("pipelined", None, None, 8),
        ("pipelined", 2, None, 2),
        ("parallel", None, "chunk_digests", 8),
        ("layerwise", None, "layer_major", 8),
        ("layerwise", 4, "layer_major", 4),
    ),
)
def test_release_cold_load_strategy_sets_the_plan_server_and_metadata(
    tmp_path,
    strategy,
    readers,
    sidecars,
    effective_readers,
):
    config = _release_config(tmp_path, cold_load_strategy=strategy, cold_load_readers=readers)
    release = config.release_benchmark

    plan_config = build_release_benchmark_plan_config(
        config,
        engine_version="0.30.0",
        generator_version="5.24.0",
        package_revisions=("vllm=0.30.0",),
        hardware_fingerprint="nvidia:NVIDIA L4",
        runtime_id="release-e2e:run",
        runtime_version="databricks-runtime-16.4",
        serving_platform="databricks",
    )

    assert plan_config.benchmark_handoff_payload_chunk_checksums is True
    assert plan_config.benchmark_handoff_cold_load_sidecars == sidecars
    assert release_server_env(release) == {
        vllm_smoke.DOCUMENT_KV_EVICT_PAGE_CACHE_ENV: "external",
        COLD_LOAD_STRATEGY_ENV: strategy,
        PARTIAL_LOAD_FRACTION_ENV: "1",
        **({} if effective_readers is None else {COLD_LOAD_READERS_ENV: str(effective_readers)}),
    }
    metadata = release.to_metadata()
    assert (metadata["cold_load_strategy"], metadata["cold_load_readers"]) == (strategy, effective_readers)
    assert plan_config.benchmark_handoff_payload_chunk_digest == "blake3"
    assert metadata.get("chunk_digest") == (None if sidecars is None else "blake3")


def test_release_scale_table_makes_every_side_use_one_byte_kv(tmp_path):
    digest = "a" * 64
    config = _release_config(tmp_path, kv_scale_table="dbfs:/Volumes/c/s/v/table.f32", kv_scale_table_sha256=digest)
    release = config.release_benchmark
    plan_config = build_release_benchmark_plan_config(
        config, engine_version="0.30.0", generator_version="5.24.0", package_revisions=("vllm=0.30.0",), hardware_fingerprint="nvidia:NVIDIA L4",
        runtime_id="release-e2e:run", runtime_version="databricks-runtime-16.4", serving_platform="databricks",
    )
    assert (plan_config.model_dtype, plan_config.benchmark_handoff_dtype, plan_config.runtime_kv_dtype) == ("bfloat16", "int8_scaled", "int8_scaled")
    assert plan_config.layout_version == f"qwen3-v1+int8:{digest}"
    server, generator = release_server_env(release), vllm_smoke.release_generator_env(config)
    assert server["CACHET_KV_SCALE_TABLE"] == generator["CACHET_KV_SCALE_TABLE"] == "/dbfs/Volumes/c/s/v/table.f32"
    assert generator["CACHET_TRANSFORMERS_TORCH_DTYPE"] == "bfloat16"
    assert release.to_metadata()["kv_scale_table"] == {"path": "dbfs:/Volumes/c/s/v/table.f32", "sha256": digest}
    further = VLLMReleaseBenchmarkConfig.further_arm(release, {"cache_method": "infoflow_kv"})
    assert further.handoff_layout == release.handoff_layout and further.handoff_layout.bytes_per_token * 2 == 147456


@pytest.mark.parametrize(("digest", "named", "other"), (("blake3", {"chunk_digest": "blake3"}, {}), ("sha256", {}, {"chunk_digest": "blake3"})))
def test_release_chunk_digest_reaches_the_handoff_command_and_the_load_check(tmp_path, digest, named, other):
    config = _release_config(tmp_path, chunk_digest=digest)
    release = config.release_benchmark
    plan_config = build_release_benchmark_plan_config(
        config, engine_version="0.30.0", generator_version="5.24.0", package_revisions=("vllm=0.30.0",), hardware_fingerprint="nvidia:NVIDIA L4",
        runtime_id="release-e2e:run", runtime_version="databricks-runtime-16.4", serving_platform="databricks",
    )
    plan = build_v1_benchmark_plan(plan_config)
    generate = [command for command in plan.commands if command.name.startswith("generate-")]
    assert generate and all(command.argv[command.argv.index("--payload-chunk-digest") + 1] == digest for command in generate)
    # Like a stored handoff, metadata that names no digest means SHA-256.
    assert release.to_metadata().get("chunk_digest", "sha256") == digest

    telemetry = tmp_path / "telemetry.jsonl"
    telemetry.write_text("".join(
        json.dumps({"record_type": VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE, "success": True, "request_id": name, "cold_load": {"strategy": "layerwise", "readers": 8, **block}}) + "\n"
        for name, block in (("ok", named), ("other", other))
    ), encoding="utf-8")
    assert release_cold_load_strategy_issues(release, telemetry) == [f"other verified {other.get('chunk_digest', 'sha256')} chunk digests"]


@pytest.mark.parametrize(
    ("options", "message"),
    (
        ({"cold_load_strategy": "fastest"}, "cold_load_strategy must be one of serial, split"),
        ({"cold_load_strategy": "serial", "cold_load_readers": 8}, "applies only to the pipelined, parallel and"),
        ({"cold_load_strategy": "split", "cold_load_readers": 8}, "applies only to the pipelined, parallel and"),
        ({"cold_load_strategy": "layerwise", "cold_load_readers": 0}, "cold_load_readers must be a positive integer"),
        ({"cold_load_strategy": "layerwise", "cold_load_readers": True}, "cold_load_readers must be a positive integer"),
        ({"chunk_digest": "md5"}, "chunk digest must be one of sha256, blake3"),
        ({"kv_scale_table": "/t.f32"}, "kv_scale_table and kv_scale_table_sha256 go together"),
        ({"kv_scale_table": "/t.f32", "kv_scale_table_sha256": "x"}, "kv_scale_table_sha256 must be a SHA-256"),
        ({"cold_load_strategy": "serial", "chunk_digest": "sha256"}, "applies only to the parallel and layerwise"),
    ),
)
def test_release_config_validates_the_cold_load_strategy(tmp_path, options, message):
    specs = _write_raw_datasets(tmp_path / "raw")

    with pytest.raises(ValueError, match=message):
        VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs, **options)


def test_release_cold_load_strategy_issues_name_each_load_that_did_not_use_it(tmp_path):
    specs = _write_raw_datasets(tmp_path / "raw")
    telemetry = tmp_path / "telemetry.jsonl"

    def write_loads(*loads):
        telemetry.write_text(
            json.dumps({"record_type": "document_kv_prefetch"})
            + "\n"
            + "".join(
                json.dumps({"record_type": VLLM_NATIVE_PROVIDER_LOAD_RECORD_TYPE, "success": True, **load}) + "\n"
                for load in loads
            ),
            encoding="utf-8",
        )

    write_loads(
        {"request_id": "ok", "cold_load": {"strategy": "layerwise", "readers": 8, "chunk_digest": "blake3"}},
        {"request_id": "fell-back", "cold_load": {"strategy": "serial", "configured_strategy": "layerwise"}},
        {"request_id": "readers", "cold_load": {"strategy": "layerwise", "readers": 4}},
        {"request_id": "no-block"},
        {"request_id": "failed", "success": False, "cold_load": {"strategy": "serial"}},
    )
    layerwise = VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs, cold_load_strategy="layerwise", cold_load_readers=8)
    assert release_cold_load_strategy_issues(layerwise, telemetry) == [
        "fell-back loaded with serial",
        "readers loaded with 4 readers",
        "no-block loaded with serial",
    ]

    write_loads({"request_id": "serial"}, {"request_id": "partial", "cold_load": {"strategy": "serial"}})
    serial = VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs, cold_load_strategy="serial")
    assert release_cold_load_strategy_issues(serial, telemetry) == []

    write_loads({"request_id": "split", "cold_load": {"strategy": "split", "read_ns": 1}})
    split = VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs, cold_load_strategy="split")
    assert release_cold_load_strategy_issues(split, telemetry) == []

    write_loads(
        {"request_id": "default", "cold_load": {"strategy": "pipelined", "readers": 8}},
        {"request_id": "inherited", "cold_load": {"strategy": "pipelined", "readers": 2}},
    )
    pipelined = VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs, cold_load_strategy="pipelined")
    assert release_cold_load_strategy_issues(pipelined, telemetry) == ["inherited loaded with 2 readers"]


def _process_running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


@pytest.mark.skipif(not Path("/proc/self/stat").exists(), reason="needs Linux /proc")
def test_terminate_process_stops_the_servers_worker_processes(tmp_path):
    child_pid_path = tmp_path / "child.pid"
    script = (
        "import os, subprocess, sys, time\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)'])\n"
        f"open({str(child_pid_path)!r} + '.tmp', 'w').write(str(child.pid))\n"
        f"os.replace({str(child_pid_path)!r} + '.tmp', {str(child_pid_path)!r})\n"
        "time.sleep(120)\n"
    )
    server = vllm_smoke.subprocess.Popen([sys.executable, "-c", script], start_new_session=True)
    deadline = time.monotonic() + 30
    while not child_pid_path.exists():
        assert server.poll() is None and time.monotonic() < deadline
        time.sleep(0.05)
    child_pid = int(child_pid_path.read_text(encoding="utf-8"))

    vllm_smoke.terminate_process(server)

    assert server.returncode is not None
    deadline = time.monotonic() + 10
    while _process_running(child_pid):
        assert time.monotonic() < deadline, "the server's worker process survived teardown"
        time.sleep(0.05)


def test_release_arm_refuses_to_start_while_the_port_is_still_served(tmp_path, monkeypatch):
    started = []
    monkeypatch.setattr(vllm_smoke, "start_vllm_server", lambda *args, **kwargs: started.append(args))
    wait_for_port_release = vllm_smoke.wait_for_port_release
    monkeypatch.setattr(
        vllm_smoke,
        "wait_for_port_release",
        lambda config: wait_for_port_release(config, timeout_seconds=0.2),
    )
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        config = _release_config(tmp_path, port=listener.getsockname()[1])

        with pytest.raises(RuntimeError, match="still accepting connections"):
            with vllm_smoke.release_command_context(config)(f"{ISOLATED_ARM_COMMAND_PREFIX}{BASELINE_PREFILL_ARM}"):
                pytest.fail("the arm must not run against a lingering server")

    assert started == []
    wait_for_port_release(config, timeout_seconds=0.2)


def test_release_command_context_stops_the_server_when_startup_or_the_arm_fails(tmp_path, monkeypatch):
    config = _release_config(tmp_path, port=_free_port())
    events: list[tuple[str, ...]] = []

    def start(config, python_executable, log_path, *, telemetry_jsonl=None, served_checkpoint=None):
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("server log", encoding="utf-8")
        events.append(("start", log_path.name))
        return object()

    def never_ready(*args, **kwargs):
        raise RuntimeError("server never became ready")

    monkeypatch.setattr(vllm_smoke, "start_vllm_server", start)
    monkeypatch.setattr(vllm_smoke, "terminate_process", lambda server: events.append(("stop",)))
    monkeypatch.setattr(vllm_smoke, "wait_for_server", never_ready)
    context = vllm_smoke.release_command_context(config)

    with pytest.raises(RuntimeError, match="never became ready"):
        with context(f"{ISOLATED_ARM_COMMAND_PREFIX}{BASELINE_PREFILL_ARM}"):
            pytest.fail("the arm must not run when its server is not ready")
    assert events == [("start", f"vllm-server-{BASELINE_PREFILL_ARM}.log"), ("stop",)]
    copied_log = config.output_dir / f"vllm-server-{BASELINE_PREFILL_ARM}.log"
    assert copied_log.read_text(encoding="utf-8") == "server log"

    events.clear()
    monkeypatch.setattr(vllm_smoke, "wait_for_server", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="arm failed"):
        with context(f"{ISOLATED_ARM_COMMAND_PREFIX}{CACHE_REUSE_ARM}"):
            raise ValueError("arm failed")
    assert events == [("start", f"vllm-server-{CACHE_REUSE_ARM}.log"), ("stop",)]


def test_release_benchmark_fails_the_run_when_an_arm_fails(tmp_path, monkeypatch):
    config, servers, _budget_checks = _patch_release_runtime(monkeypatch, tmp_path)

    def wait(server, log_path, config, **kwargs):
        if CACHE_REUSE_ARM in log_path.name:
            raise RuntimeError("cache arm server exited")

    monkeypatch.setattr(vllm_smoke, "wait_for_server", wait)

    with pytest.raises(
        RuntimeError,
        match=f"release benchmark command '{ISOLATED_ARM_COMMAND_PREFIX}{CACHE_REUSE_ARM}' failed: "
        "RuntimeError: cache arm server exited",
    ):
        run_vllm_release_benchmark(config, _metadata())

    plan_execution = json.loads(config.release_plan_execution_path.read_text(encoding="utf-8"))
    assert plan_execution["ok"] is False
    assert [name for name, _server in servers] == [
        f"vllm-server-{BASELINE_PREFILL_ARM}.log",
        f"vllm-server-{CACHE_REUSE_ARM}.log",
    ]
    assert not config.release_evidence_gate_path.exists()


def test_parse_args_builds_release_benchmark_with_long_context(tmp_path):
    specs = _write_raw_datasets(tmp_path / "raw")

    config = parse_args(
        [
            "--benchmark-id",
            "release",
            "--output-dir",
            str(tmp_path / "output"),
            *(argument for spec in specs for argument in ("--release-raw-dataset", spec)),
        ]
    )

    assert config.release_benchmark is not None
    assert config.release_benchmark.limit_per_dataset == vllm_smoke.RELEASE_LIMIT_PER_DATASET == 54
    assert config.release_benchmark.cold_load_strategy == vllm_smoke.RELEASE_COLD_LOAD_STRATEGY == "layerwise"
    assert config.release_benchmark.cold_load_readers is None
    assert config.release_benchmark.effective_cold_load_readers == vllm_smoke.RELEASE_COLD_LOAD_READERS == 8
    assert config.max_model_len == vllm_smoke.RELEASE_MAX_MODEL_LEN
    assert config.gpu_memory_utilization == vllm_smoke.RELEASE_GPU_MEMORY_UTILIZATION == 0.70
    smoke = parse_args(["--benchmark-id", "smoke", "--output-dir", str(tmp_path)])
    assert smoke.max_model_len == vllm_smoke.DEFAULT_MAX_MODEL_LEN
    assert smoke.gpu_memory_utilization == vllm_smoke.DEFAULT_GPU_MEMORY_UTILIZATION


def test_parse_args_declares_the_release_cold_load_strategy(tmp_path):
    specs = _write_raw_datasets(tmp_path / "raw")

    config = parse_args(
        [
            "--benchmark-id",
            "release",
            "--output-dir",
            str(tmp_path / "output"),
            *(argument for spec in specs for argument in ("--release-raw-dataset", spec)),
            "--release-cold-load-strategy",
            "parallel",
            "--release-cold-load-readers",
            "4",
        ]
    )

    assert config.release_benchmark is not None
    assert (config.release_benchmark.cold_load_strategy, config.release_benchmark.cold_load_readers) == (
        "parallel",
        4,
    )


def test_programmatic_release_config_uses_release_sizing_unless_overridden(tmp_path):
    config = _release_config(tmp_path)
    assert config.max_model_len == vllm_smoke.RELEASE_MAX_MODEL_LEN
    assert config.gpu_memory_utilization == vllm_smoke.RELEASE_GPU_MEMORY_UTILIZATION
    assert VLLMReleaseBenchmarkConfig(raw_dataset_specs=config.release_benchmark.raw_dataset_specs).limit_per_dataset == 54
    for limit in (None, 0, True):
        with pytest.raises(ValueError, match="limit_per_dataset must be a positive integer"):
            VLLMReleaseBenchmarkConfig(
                raw_dataset_specs=config.release_benchmark.raw_dataset_specs,
                limit_per_dataset=limit,
            )

    overridden = VLLMSmokeBenchmarkConfig(
        benchmark_id="release-e2e",
        output_dir=tmp_path / "output",
        max_model_len=32768,
        gpu_memory_utilization=0.6,
        release_benchmark=config.release_benchmark,
    )
    assert (overridden.max_model_len, overridden.gpu_memory_utilization) == (32768, 0.6)


@pytest.mark.parametrize(
    ("option", "message"),
    (
        ("dataset_specs", "do not combine"),
        ("payload_cache_max_bytes", "payload cache to be disabled"),
    ),
)
def test_release_benchmark_rejects_conflicting_smoke_options(tmp_path, option, message):
    specs = _write_raw_datasets(tmp_path / "raw")
    overrides = {"dataset_specs": specs} if option == "dataset_specs" else {option: 1024}

    with pytest.raises(ValueError, match=message):
        VLLMSmokeBenchmarkConfig(
            benchmark_id="release",
            output_dir=tmp_path / "output",
            release_benchmark=VLLMReleaseBenchmarkConfig(raw_dataset_specs=specs),
            **overrides,
        )
