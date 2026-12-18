"""Databricks runs/submit payload helpers for engine KV-connector probes."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from document_kv_cache._hardware_targets import (
    SUPPORTED_V1_HARDWARE_TARGETS,
    databricks_node_type_for_hardware_target,
)
from document_kv_cache.databricks_job import (
    DEFAULT_AWS_SINGLE_NODE_GPU_NODE_TYPE,
    DEFAULT_DATABRICKS_DATA_SECURITY_MODE,
    DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS,
    DEFAULT_DATABRICKS_SPARK_VERSION,
    DEFAULT_DATABRICKS_TASK_MAX_RETRIES,
    DatabricksSingleNodeGPUClusterConfig,
    _validated_databricks_run_timeout_seconds,
    _validated_databricks_task_max_retries,
    build_single_node_gpu_cluster,
)
from document_kv_cache.engine_adapters import PayloadMode, ServingBackend
from document_kv_cache.native_probe_factories import (
    SGLANG_NATIVE_PROBE_DELEGATE_ENV,
    SGLANG_NATIVE_PROBE_FACTORY,
    VLLM_NATIVE_PROBE_DELEGATE_ENV,
    VLLM_NATIVE_PROBE_FACTORY,
    native_probe_adapter_contract_to_record,
)
from document_kv_cache._native_probe_metadata import (
    SGLANG_NATIVE_PROBE_DELEGATE_FACTORY,
    SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY,
    SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,
    VLLM_NATIVE_PROBE_DELEGATE_FACTORY,
    VLLM_PROVIDER_BACKED_CONNECTOR_FACTORY,
    VLLM_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,
    validate_known_native_delegate_metadata,
)
from document_kv_cache._databricks_engine_probe_runner import run_engine_probe_task
from document_kv_cache.probe_fixtures import DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES
from document_kv_cache.release_evidence import REQUIRED_ENGINE_PROBE_BACKENDS
from document_kv_cache.serving_env import (
    GPU_RUNTIME_FLASHINFER_LOGGING_LEVEL,
    GPU_RUNTIME_PYTHONWARNINGS,
    PIP_BOOTSTRAP_CONSTRAINTS,
    SGLANG_DEPENDENCY_CONSTRAINTS,
    VLLM_DEPENDENCY_CONSTRAINTS,
    VLLM_PACKAGE_INDEX_URLS,
    VLLM_RUNTIME_LOCK_FILENAME,
    VLLM_RUNTIME_LOCK_SHA256,
    VIRTUALENV_BOOTSTRAP_SHA256,
    VIRTUALENV_BOOTSTRAP_URL,
    VIRTUALENV_BOOTSTRAP_VERSION,
    vllm_runtime_install_requirements,
)
from document_kv_cache.storage import local_path


DEFAULT_DATABRICKS_ENGINE_PROBE_RUN_NAME = "cachet-engine-probe"
DEFAULT_DATABRICKS_ENGINE_PROBE_TASK_KEY = "document_kv_engine_probe"
DEFAULT_DATABRICKS_ENGINE_PROBE_PURPOSE = "cachet-engine-probe"
DEFAULT_DATABRICKS_ENGINE_PROBE_BACKEND_CONFIG_KEY = "probes"
ENGINE_PROBE_TARGETS_RECORD_TYPE = "document_kv.engine_probe_targets.v1"
ENGINE_PROBE_TARGETS_SCHEMA_VERSION = 1
_PROVIDER_BACKED_NATIVE_PROBE_OPTION_NAMES = {
    ServingBackend.VLLM: "--provider-backed-vllm-native-probe",
    ServingBackend.SGLANG: "--provider-backed-sglang-native-probe",
}
_PROVIDER_BACKED_NATIVE_PROBE_FACTORIES = {
    ServingBackend.VLLM: VLLM_NATIVE_PROBE_FACTORY,
    ServingBackend.SGLANG: SGLANG_NATIVE_PROBE_FACTORY,
}
_PROVIDER_BACKED_NATIVE_PROBE_DELEGATE_FACTORIES = {
    ServingBackend.VLLM: VLLM_NATIVE_PROBE_DELEGATE_FACTORY,
    ServingBackend.SGLANG: SGLANG_NATIVE_PROBE_DELEGATE_FACTORY,
}
_PROVIDER_BACKED_NATIVE_PROBE_METADATA = {
    ServingBackend.VLLM: VLLM_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,
    ServingBackend.SGLANG: SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA,
}
_ENGINE_PROBE_TARGETS_ENVELOPE_KEYS = frozenset(
    {
        "record_type",
        "schema_version",
        "release_safe",
        DEFAULT_DATABRICKS_ENGINE_PROBE_BACKEND_CONFIG_KEY,
    }
)
_ENGINE_PROBE_TARGET_KEYS = frozenset(
    {
        "backend",
        "expected_backend",
        "handoff_json",
        "probe_factory",
        "output_json",
        "probe_output_json",
        "payload_uri",
        "task_key",
        "engine_version",
        "allow_non_native_probe",
        "metadata",
        "native_probe_delegate_factory",
        "actions_output_json",
        "connector_actions_output_json",
        "fixture_output_dir",
        "fixture_payload_mode",
        "pip_packages",
        "vllm_runtime_preflight_output_json",
        "vllm_runtime_preflight_layer_names_json",
        "sglang_runtime_preflight_output_json",
        "sglang_runtime_preflight_launch_config_json",
        "native_probe_factories_output_json",
    }
)


def _provider_backed_native_probe_runtime_packages(
    backend: ServingBackend,
) -> tuple[str, ...]:
    """Return the exact runtime requirements for a release-safe native probe."""

    if backend == ServingBackend.VLLM:
        return vllm_runtime_install_requirements()
    if backend == ServingBackend.SGLANG:
        return SGLANG_DEPENDENCY_CONSTRAINTS
    raise ValueError(f"Unsupported serving backend {backend!r}")


ENGINE_PROBE_RUNNER_SCRIPT = """from __future__ import annotations

import argparse
from hashlib import sha256
import os
import platform
import subprocess
import sys
import urllib.parse
import urllib.request
import zipfile

DEFAULT_SERVING_VENV_DIR = "/local_disk0/cachet/engine-probe-venv"
VIRTUALENV_BOOTSTRAP_VERSION = __CACHET_VIRTUALENV_BOOTSTRAP_VERSION__
VIRTUALENV_BOOTSTRAP_URL = __CACHET_VIRTUALENV_BOOTSTRAP_URL__
VIRTUALENV_BOOTSTRAP_SHA256 = __CACHET_VIRTUALENV_BOOTSTRAP_SHA256__
PIP_BOOTSTRAP_CONSTRAINTS = __CACHET_PIP_BOOTSTRAP_CONSTRAINTS__
VLLM_PACKAGE_INDEX_URLS = __CACHET_VLLM_PACKAGE_INDEX_URLS__
VLLM_LOCKED_DIRECT_REQUIREMENTS = __CACHET_VLLM_LOCKED_DIRECT_REQUIREMENTS__
VLLM_RUNTIME_LOCK_MEMBER = __CACHET_VLLM_RUNTIME_LOCK_MEMBER__
VLLM_RUNTIME_LOCK_SHA256 = __CACHET_VLLM_RUNTIME_LOCK_SHA256__
GPU_RUNTIME_FLASHINFER_LOGGING_LEVEL = __GPU_RUNTIME_FLASHINFER_LOGGING_LEVEL__
GPU_RUNTIME_PYTHONWARNINGS = __GPU_RUNTIME_PYTHONWARNINGS__
VLLM_ENGINE_PROBE_CHILD_CODE = '''import os
import sys

if (
    os.environ.get("FLASHINFER_LOGGING_LEVEL")
    != __GPU_RUNTIME_FLASHINFER_LOGGING_LEVEL__
    or os.environ.get("PYTHONWARNINGS") != __GPU_RUNTIME_PYTHONWARNINGS__
    or tuple(sys.warnoptions)
    != tuple(__GPU_RUNTIME_PYTHONWARNINGS__.split(","))
    or not sys.flags.safe_path
    or "PYTHONHOME" in os.environ
    or "PYTHONPATH" in os.environ
):
    raise RuntimeError(
        "vLLM engine-probe child lacks the pinned CUDA warning startup policy"
    )

_virtual_env = os.environ.get("VIRTUAL_ENV")
if _virtual_env is not None:
    _venv_bindir = "Scripts" if os.name == "nt" else "bin"
    _venv_python = os.path.join(_virtual_env, _venv_bindir, "python")
    if os.path.realpath(sys.executable) != os.path.realpath(_venv_python):
        raise RuntimeError("vLLM engine-probe child has an invalid VIRTUAL_ENV")

from document_kv_cache._databricks_engine_probe_runner import run_engine_probe_task

raise SystemExit(run_engine_probe_task(sys.argv[1:]))
'''


def _cluster_file_path(uri: str) -> str:
    if uri.startswith("dbfs:/"):
        return "/dbfs/" + uri.removeprefix("dbfs:/").lstrip("/")
    return uri


def _venv_python(venv_dir: str) -> str:
    bindir = "Scripts" if os.name == "nt" else "bin"
    return os.path.join(venv_dir, bindir, "python")


def _pip_subprocess_environment() -> dict[str, str]:
    env = dict(os.environ)
    for variable_name in tuple(env):
        if variable_name.upper().startswith("PIP_"):
            env.pop(variable_name)
    for variable_name in ("PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"):
        env.pop(variable_name, None)
    env.update(
        {
            "PIP_CONFIG_FILE": os.devnull,
            "PIP_DISABLE_PIP_VERSION_CHECK": "1",
            "PIP_NO_INPUT": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONSAFEPATH": "1",
        }
    )
    return env


def _expected_backend(argv: list[str]) -> str | None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--expected-backend")
    args, _remaining = parser.parse_known_args(argv)
    return args.expected_backend


def _vllm_child_environment(
    base_env: dict[str, str],
    *,
    expected_virtual_env: str | None = None,
) -> dict[str, str]:
    env = dict(base_env)
    for variable_name in ("PYTHONHOME", "PYTHONPATH"):
        env.pop(variable_name, None)
    # Red Hat-patched OpenSSL bundled in the vLLM environment's wheels forces
    # FIPS mode whenever this is set, even to the 0 Databricks Runtime 18 sets.
    if env.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del env["OPENSSL_FORCE_FIPS_MODE"]
    if expected_virtual_env is None:
        env.pop("VIRTUAL_ENV", None)
    elif env.get("VIRTUAL_ENV") != expected_virtual_env:
        raise RuntimeError("vLLM engine-probe child VIRTUAL_ENV differs")
    env.update(
        {
            "FLASHINFER_LOGGING_LEVEL": GPU_RUNTIME_FLASHINFER_LOGGING_LEVEL,
            "PYTHONNOUSERSITE": "1",
            "PYTHONSAFEPATH": "1",
            "PYTHONWARNINGS": GPU_RUNTIME_PYTHONWARNINGS,
        }
    )
    return env


def _run_vllm_child(
    python_executable: str,
    argv: list[str],
    *,
    base_env: dict[str, str],
    expected_virtual_env: str | None = None,
) -> int:
    return subprocess.call(
        [
            python_executable,
            "-P",
            "-c",
            VLLM_ENGINE_PROBE_CHILD_CODE,
            *argv,
        ],
        env=_vllm_child_environment(
            base_env,
            expected_virtual_env=expected_virtual_env,
        ),
    )


def _create_serving_venv(venv_dir: str) -> None:
    env = _pip_subprocess_environment()
    try:
        subprocess.check_call(
            [sys.executable, "-m", "venv", "--clear", venv_dir],
            env=env,
        )
    except subprocess.CalledProcessError:
        bootstrap = _materialize_virtualenv_bootstrap(os.path.dirname(venv_dir))
        subprocess.check_call(
            [sys.executable, bootstrap, "--clear", venv_dir],
            env=env,
        )


def _file_sha256(path: str) -> str:
    digest = sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _materialize_virtualenv_bootstrap(output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    target = os.path.join(
        output_dir,
        "virtualenv-"
        + VIRTUALENV_BOOTSTRAP_VERSION
        + "-"
        + VIRTUALENV_BOOTSTRAP_SHA256[:16]
        + ".pyz",
    )
    if os.path.exists(target):
        observed = _file_sha256(target)
        if observed != VIRTUALENV_BOOTSTRAP_SHA256:
            raise RuntimeError("virtualenv bootstrap SHA-256 mismatch: " + observed)
        return target
    temporary = target + ".tmp"
    request = urllib.request.Request(
        VIRTUALENV_BOOTSTRAP_URL,
        headers={"User-Agent": "cachet-engine-probe-bootstrap"},
    )
    try:
        with urllib.request.urlopen(request, timeout=120.0) as response:
            with open(temporary, "wb") as stream:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    stream.write(chunk)
        observed = _file_sha256(temporary)
        if observed != VIRTUALENV_BOOTSTRAP_SHA256:
            raise RuntimeError("downloaded virtualenv bootstrap SHA-256 mismatch: " + observed)
        os.replace(temporary, target)
    except Exception:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise
    return target


def _venv_subprocess_env(venv_dir: str) -> dict[str, str]:
    env = _pip_subprocess_environment()
    env["VIRTUAL_ENV"] = venv_dir
    env["PATH"] = os.path.dirname(_venv_python(venv_dir)) + os.pathsep + env.get("PATH", "")
    return env


def _runner_script_path() -> str:
    # Databricks' wrapper does not define __file__, but compile() preserves the
    # exact downloaded path on this function's code object.
    script_path = sys._getframe().f_code.co_filename
    if not script_path:
        raise RuntimeError("Cannot determine generated engine-probe runner script path")
    return os.path.realpath(script_path)


def _pip_package_name(package: str) -> str:
    normalized = package.strip()
    name_chars = []
    for char in normalized:
        if char.isalnum() or char in {"-", "_", "."}:
            name_chars.append(char)
            continue
        break
    return "".join(name_chars).replace("_", "-").lower()


def _is_patched_vllm_spec(package: str) -> bool:
    decoded_package = urllib.parse.unquote(package)
    return (
        _pip_package_name(package) == "vllm"
        and "vllm-0.30.0+cu129-1cachete5m2" in decoded_package
        and "#sha256=" in package
    )


def _vllm_index_args() -> list[str]:
    return [
        argument
        for index_url in VLLM_PACKAGE_INDEX_URLS
        for argument in ("--extra-index-url", index_url)
    ]


def _validate_locked_vllm_runtime_packages(packages: list[str]) -> str | None:
    patched_specs = [package for package in packages if _is_patched_vllm_spec(package)]
    if not patched_specs:
        return None
    if len(patched_specs) != 1:
        raise RuntimeError("locked vLLM probe requires exactly one patched vLLM wheel")
    non_vllm = {
        _pip_package_name(package): package
        for package in packages
        if _pip_package_name(package) != "vllm"
    }
    expected = {
        _pip_package_name(package): package
        for package in VLLM_LOCKED_DIRECT_REQUIREMENTS
    }
    if non_vllm != expected:
        raise RuntimeError(
            "locked vLLM probe package declaration must match the reviewed direct closure"
        )
    return patched_specs[0]


def _validate_vllm_lock_platform() -> None:
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("vLLM runtime lock requires CPython 3.11")
    if sys.platform != "linux":
        raise RuntimeError("vLLM runtime lock requires Linux")
    if platform.machine().lower() not in {"x86_64", "amd64"}:
        raise RuntimeError("vLLM runtime lock requires x86_64")
    if platform.libc_ver() != ("glibc", "2.35"):
        raise RuntimeError("vLLM runtime lock requires glibc 2.35")


def _materialize_vllm_runtime_lock(
    package_wheel_uris: list[str] | None,
    *,
    venv_dir: str,
) -> str:
    matches = []
    for package_wheel_uri in package_wheel_uris or ():
        wheel_path = _cluster_file_path(package_wheel_uri)
        try:
            with zipfile.ZipFile(wheel_path) as wheel:
                lock_bytes = wheel.read(VLLM_RUNTIME_LOCK_MEMBER)
        except (OSError, KeyError, zipfile.BadZipFile):
            continue
        matches.append((wheel_path, lock_bytes))
    if len(matches) != 1:
        raise RuntimeError(
            "locked vLLM probe requires exactly one Cachet wheel containing "
            + VLLM_RUNTIME_LOCK_MEMBER
        )
    _wheel_path, lock_bytes = matches[0]
    observed_digest = sha256(lock_bytes).hexdigest()
    if observed_digest != VLLM_RUNTIME_LOCK_SHA256:
        raise RuntimeError(
            "Packaged vLLM runtime lock failed its content hash: "
            + observed_digest
        )
    lock_path = os.path.join(venv_dir, os.path.basename(VLLM_RUNTIME_LOCK_MEMBER))
    with open(lock_path, "wb") as stream:
        stream.write(lock_bytes)
    return lock_path


def _install_runtime_packages(argv: list[str]) -> tuple[list[str], int | None]:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--pip-package", action="append")
    parser.add_argument("--pip-override-package", action="append")
    parser.add_argument("--package-wheel-uri", action="append")
    parser.add_argument("--serving-venv-dir")
    parser.add_argument("--skip-runtime-package-install", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    if args.skip_runtime_package_install or not (args.pip_package or args.package_wheel_uri):
        return remaining, None
    venv_dir = _cluster_file_path(
        args.serving_venv_dir
        or os.environ.get("CACHET_ENGINE_PROBE_VENV_DIR", DEFAULT_SERVING_VENV_DIR)
    )
    _create_serving_venv(venv_dir)
    venv_python = _venv_python(venv_dir)
    venv_env = _venv_subprocess_env(venv_dir)
    patched_vllm_spec = _validate_locked_vllm_runtime_packages(args.pip_package or [])
    if args.pip_package:
        if patched_vllm_spec is not None:
            _validate_vllm_lock_platform()
            lock_path = _materialize_vllm_runtime_lock(
                args.package_wheel_uri,
                venv_dir=venv_dir,
            )
            # The lock omits vllm itself, which lock entries such as vllm-bnb-plugin
            # depend on; the patched wheel supplies it next and `pip check` follows.
            subprocess.check_call(
                [
                    venv_python,
                    "-m",
                    "pip",
                    "install",
                    "--require-hashes",
                    "--no-deps",
                    "--only-binary",
                    ":all:",
                    "--requirement",
                    lock_path,
                ],
                env=venv_env,
            )
            subprocess.check_call(
                [venv_python, "-m", "pip", "install", "--no-deps", patched_vllm_spec],
                env=venv_env,
            )
        else:
            subprocess.check_call(
                [venv_python, "-m", "pip", "install", "--upgrade", *PIP_BOOTSTRAP_CONSTRAINTS],
                env=venv_env,
            )
            index_args = (
                _vllm_index_args()
                if any(_pip_package_name(package) == "vllm" for package in args.pip_package)
                else []
            )
            subprocess.check_call(
                [venv_python, "-m", "pip", "install", *index_args, *args.pip_package],
                env=venv_env,
            )
    elif args.package_wheel_uri:
        subprocess.check_call(
            [venv_python, "-m", "pip", "install", "--upgrade", *PIP_BOOTSTRAP_CONSTRAINTS],
            env=venv_env,
        )
    if args.pip_override_package:
        if patched_vllm_spec is not None:
            raise RuntimeError("locked vLLM probe does not permit pip overrides")
        subprocess.check_call(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                "--no-deps",
                *args.pip_override_package,
            ],
            env=venv_env,
        )
    for package_wheel_uri in args.package_wheel_uri or ():
        subprocess.check_call(
            [
                venv_python,
                "-m",
                "pip",
                "install",
                "--no-deps",
                _cluster_file_path(package_wheel_uri),
            ],
            env=venv_env,
        )
    if patched_vllm_spec is not None:
        subprocess.check_call(
            [venv_python, "-m", "pip", "check"],
            env=venv_env,
        )
        verification_code = (
            "import json,sys; "
            "from document_kv_cache.serving_env import "
            "verify_installed_vllm_runtime_lock; "
            "print(json.dumps(verify_installed_vllm_runtime_lock(sys.argv[1]), "
            "sort_keys=True))"
        )
        subprocess.check_call(
            [venv_python, "-c", verification_code, patched_vllm_spec],
            env=venv_env,
        )
    if _expected_backend(remaining) == "vllm":
        return (
            remaining,
            _run_vllm_child(
                venv_python,
                remaining,
                base_env=venv_env,
                expected_virtual_env=venv_dir,
            ),
        )
    return (
        remaining,
        subprocess.call(
            [
                venv_python,
                _runner_script_path(),
                "--skip-runtime-package-install",
                *remaining,
            ],
            env=venv_env,
        ),
    )

if __name__ == "__main__":
    remaining_args, reexec_exit_code = _install_runtime_packages(sys.argv[1:])
    if reexec_exit_code is not None:
        if reexec_exit_code:
            raise SystemExit(reexec_exit_code)
    elif _expected_backend(remaining_args) == "vllm":
        exit_code = _run_vllm_child(
            sys.executable,
            remaining_args,
            base_env=_pip_subprocess_environment(),
        )
        if exit_code:
            raise SystemExit(exit_code)
    else:
        from document_kv_cache._databricks_engine_probe_runner import run_engine_probe_task

        exit_code = run_engine_probe_task(remaining_args)
        if exit_code:
            raise SystemExit(exit_code)
""".replace(
    "__CACHET_VIRTUALENV_BOOTSTRAP_VERSION__",
    repr(VIRTUALENV_BOOTSTRAP_VERSION),
).replace(
    "__CACHET_VIRTUALENV_BOOTSTRAP_URL__",
    repr(VIRTUALENV_BOOTSTRAP_URL),
).replace(
    "__CACHET_VIRTUALENV_BOOTSTRAP_SHA256__",
    repr(VIRTUALENV_BOOTSTRAP_SHA256),
).replace(
    "__CACHET_PIP_BOOTSTRAP_CONSTRAINTS__",
    repr(PIP_BOOTSTRAP_CONSTRAINTS),
).replace(
    "__CACHET_VLLM_PACKAGE_INDEX_URLS__",
    repr(VLLM_PACKAGE_INDEX_URLS),
).replace(
    "__CACHET_VLLM_LOCKED_DIRECT_REQUIREMENTS__",
    repr(VLLM_DEPENDENCY_CONSTRAINTS[1:]),
).replace(
    "__CACHET_VLLM_RUNTIME_LOCK_MEMBER__",
    repr(f"document_kv_cache/runtime_locks/{VLLM_RUNTIME_LOCK_FILENAME}"),
).replace(
    "__CACHET_VLLM_RUNTIME_LOCK_SHA256__",
    repr(VLLM_RUNTIME_LOCK_SHA256),
).replace(
    "__GPU_RUNTIME_FLASHINFER_LOGGING_LEVEL__",
    repr(GPU_RUNTIME_FLASHINFER_LOGGING_LEVEL),
).replace(
    "__GPU_RUNTIME_PYTHONWARNINGS__",
    repr(GPU_RUNTIME_PYTHONWARNINGS),
)

__all__ = [
    "DEFAULT_DATABRICKS_ENGINE_PROBE_RUN_NAME",
    "DEFAULT_DATABRICKS_ENGINE_PROBE_TASK_KEY",
    "DEFAULT_DATABRICKS_ENGINE_PROBE_PURPOSE",
    "DEFAULT_DATABRICKS_ENGINE_PROBE_BACKEND_CONFIG_KEY",
    "ENGINE_PROBE_RUNNER_SCRIPT",
    "SGLANG_NATIVE_PROBE_DELEGATE_FACTORY",
    "SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY",
    "SGLANG_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA",
    "VLLM_NATIVE_PROBE_DELEGATE_FACTORY",
    "VLLM_PROVIDER_BACKED_CONNECTOR_FACTORY",
    "VLLM_PROVIDER_BACKED_CONNECTOR_FACTORY_METADATA",
    "DatabricksEngineProbeJobConfig",
    "DatabricksEngineProbeMatrixJobConfig",
    "DatabricksEngineProbeTargetConfig",
    "DatabricksEngineProbeTargetsFile",
    "build_databricks_engine_probe_run_submit_payload",
    "build_databricks_engine_probe_matrix_run_submit_payload",
    "read_databricks_engine_probe_targets_json",
    "read_databricks_engine_probe_targets_file_json",
    "run_engine_probe_task",
    "write_databricks_engine_probe_run_submit_json",
    "write_databricks_engine_probe_matrix_run_submit_json",
    "write_databricks_engine_probe_runner_script",
    "main",
]


@dataclass(frozen=True, slots=True)
class DatabricksEngineProbeTargetsFile:
    """Parsed backend-target JSON plus any release-safety envelope metadata."""

    probe_targets: tuple["DatabricksEngineProbeTargetConfig", ...]
    release_safe: bool = False

    def __post_init__(self) -> None:
        if type(self.release_safe) is not bool:
            raise ValueError("release_safe must be a boolean")
        if not self.probe_targets:
            raise ValueError("probe_targets must be non-empty")
        object.__setattr__(self, "probe_targets", tuple(self.probe_targets))


@dataclass(frozen=True, slots=True)
class DatabricksEngineProbeTargetConfig:
    """One backend-specific native block-manager probe target."""

    expected_backend: ServingBackend | str
    handoff_json: str
    probe_factory: str
    output_json: str
    payload_uri: str | None = None
    task_key: str | None = None
    engine_version: str | None = None
    allow_non_native_probe: bool = False
    metadata: tuple[str, ...] = ()
    actions_output_json: str | None = None
    native_probe_delegate_factory: str | None = None
    fixture_output_dir: str | None = None
    fixture_payload_mode: PayloadMode | str = PayloadMode.SEGMENTED
    pip_packages: tuple[str, ...] = ()
    vllm_runtime_preflight_output_json: str | None = None
    vllm_runtime_preflight_layer_names_json: str | None = None
    sglang_runtime_preflight_output_json: str | None = None
    sglang_runtime_preflight_launch_config_json: str | None = None
    native_probe_factories_output_json: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "expected_backend", _DEFAULT_SERVING_BACKEND(self.expected_backend))
        object.__setattr__(self, "fixture_payload_mode", _DEFAULT_PAYLOAD_MODE(self.fixture_payload_mode))
        if not self.handoff_json:
            raise ValueError("handoff_json must be non-empty")
        if not self.probe_factory:
            raise ValueError("probe_factory must be non-empty")
        if not self.output_json:
            raise ValueError("output_json must be non-empty")
        if self.payload_uri is not None and not self.payload_uri:
            raise ValueError("payload_uri must be non-empty when provided")
        if self.task_key is not None and not self.task_key:
            raise ValueError("task_key must be non-empty when provided")
        if self.engine_version is not None and not self.engine_version:
            raise ValueError("engine_version must be non-empty when provided")
        if self.actions_output_json is not None and not self.actions_output_json:
            raise ValueError("actions_output_json must be non-empty when provided")
        if self.native_probe_delegate_factory is not None and not self.native_probe_delegate_factory:
            raise ValueError("native_probe_delegate_factory must be non-empty when provided")
        if self.fixture_output_dir is not None and not self.fixture_output_dir:
            raise ValueError("fixture_output_dir must be non-empty when provided")
        if self.native_probe_factories_output_json is not None and not self.native_probe_factories_output_json:
            raise ValueError("native_probe_factories_output_json must be non-empty when provided")
        _DEFAULT_DERIVE_FIXTURE_ACTIONS_OUTPUT(self)
        _DEFAULT_DERIVE_VLLM_FIXTURE_RUNTIME_PREFLIGHT_LAYER_NAMES(self, label="engine probe target")
        _DEFAULT_VALIDATE_VLLM_RUNTIME_PREFLIGHT_CONFIG(self, label="engine probe target")
        _DEFAULT_VALIDATE_SGLANG_RUNTIME_PREFLIGHT_CONFIG(self, label="engine probe target")
        if self.fixture_output_dir is not None:
            _DEFAULT_VALIDATE_FIXTURE_OUTPUT_DIR(self.fixture_output_dir)
            _DEFAULT_VALIDATE_FIXTURE_HANDOFF_JSON(
                handoff_json=self.handoff_json,
                fixture_output_dir=self.fixture_output_dir,
            )
            _DEFAULT_VALIDATE_FIXTURE_PAYLOAD_URI(
                payload_uri=self.payload_uri,
                fixture_output_dir=self.fixture_output_dir,
            )
        _DEFAULT_VALIDATE_RUNNER_OUTPUT_PATHS(self, label="engine probe target")
        if type(self.allow_non_native_probe) is not bool:
            raise ValueError("allow_non_native_probe must be a boolean")
        _DEFAULT_VALIDATE_METADATA_ITEMS(self.metadata)
        object.__setattr__(self, "metadata", tuple(self.metadata))
        _DEFAULT_VALIDATE_KNOWN_NATIVE_DELEGATE_METADATA(
            expected_backend=self.expected_backend,
            native_probe_delegate_factory=self.native_probe_delegate_factory,
            metadata=self.metadata,
            label="engine probe target",
        )
        _DEFAULT_VALIDATE_PIP_PACKAGES(self.pip_packages, field_name="pip_packages")
        object.__setattr__(self, "pip_packages", tuple(self.pip_packages))


@dataclass(frozen=True, slots=True)
class DatabricksEngineProbeMatrixJobConfig:
    """A release-oriented Databricks job that runs native probes for required backends."""

    probe_targets: Sequence[DatabricksEngineProbeTargetConfig]
    runner_python_file: str
    run_name: str = DEFAULT_DATABRICKS_ENGINE_PROBE_RUN_NAME
    node_type_id: str = DEFAULT_AWS_SINGLE_NODE_GPU_NODE_TYPE
    spark_version: str = DEFAULT_DATABRICKS_SPARK_VERSION
    data_security_mode: str = DEFAULT_DATABRICKS_DATA_SECURITY_MODE
    single_user_name: str | None = None
    wheel_uri: str | None = None
    release_safe: bool = False
    availability: str = "ON_DEMAND"
    zone_id: str = "auto"
    custom_tags: Mapping[str, str] = field(default_factory=dict)
    extra_wheel_uris: tuple[str, ...] = ()
    serial_tasks: bool = False
    extra_pip_packages: tuple[str, ...] = ()
    run_timeout_seconds: int = DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS
    task_max_retries: int = DEFAULT_DATABRICKS_TASK_MAX_RETRIES

    def __post_init__(self) -> None:
        if not self.probe_targets:
            raise ValueError("probe_targets must be non-empty")
        if not self.runner_python_file:
            raise ValueError("runner_python_file must be non-empty")
        if not self.run_name:
            raise ValueError("run_name must be non-empty")
        _validated_databricks_run_timeout_seconds(self.run_timeout_seconds)
        if self.run_timeout_seconds > DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS:
            raise ValueError(
                "run_timeout_seconds exceeds the four-hour engine-probe bound"
            )
        _validated_databricks_task_max_retries(self.task_max_retries)
        if self.wheel_uri is not None and not self.wheel_uri:
            raise ValueError("wheel_uri must be non-empty when provided")
        _DEFAULT_VALIDATE_WHEEL_URIS(self.extra_wheel_uris, field_name="extra_wheel_uris")
        object.__setattr__(self, "extra_wheel_uris", tuple(self.extra_wheel_uris))
        _DEFAULT_VALIDATE_PIP_PACKAGES(self.extra_pip_packages, field_name="extra_pip_packages")
        object.__setattr__(self, "extra_pip_packages", tuple(self.extra_pip_packages))
        if type(self.release_safe) is not bool:
            raise ValueError("release_safe must be a boolean")
        if type(self.serial_tasks) is not bool:
            raise ValueError("serial_tasks must be a boolean")
        targets = tuple(_DEFAULT_COERCE_PROBE_TARGET(target) for target in self.probe_targets)
        _DEFAULT_VALIDATE_PROBE_TARGET_BACKENDS(targets, release_safe=self.release_safe)
        _DEFAULT_VALIDATE_PROBE_TARGET_TASK_KEYS(targets)
        _DEFAULT_VALIDATE_RELEASE_SAFE_PROBE_TARGETS(targets, release_safe=self.release_safe)
        object.__setattr__(self, "probe_targets", targets)
        _DEFAULT_CLUSTER_CONFIG_FROM_ENGINE_PROBE_MATRIX_JOB(self)


@dataclass(frozen=True, slots=True)
class DatabricksEngineProbeJobConfig:
    handoff_json: str
    probe_factory: str
    output_json: str
    runner_python_file: str
    expected_backend: ServingBackend | str
    payload_uri: str | None = None
    run_name: str = DEFAULT_DATABRICKS_ENGINE_PROBE_RUN_NAME
    task_key: str = DEFAULT_DATABRICKS_ENGINE_PROBE_TASK_KEY
    node_type_id: str = DEFAULT_AWS_SINGLE_NODE_GPU_NODE_TYPE
    spark_version: str = DEFAULT_DATABRICKS_SPARK_VERSION
    data_security_mode: str = DEFAULT_DATABRICKS_DATA_SECURITY_MODE
    single_user_name: str | None = None
    wheel_uri: str | None = None
    engine_version: str | None = None
    allow_non_native_probe: bool = False
    metadata: tuple[str, ...] = ()
    release_safe: bool = False
    availability: str = "ON_DEMAND"
    zone_id: str = "auto"
    custom_tags: Mapping[str, str] = field(default_factory=dict)
    actions_output_json: str | None = None
    native_probe_delegate_factory: str | None = None
    fixture_output_dir: str | None = None
    fixture_payload_mode: PayloadMode | str = PayloadMode.SEGMENTED
    extra_wheel_uris: tuple[str, ...] = ()
    extra_pip_packages: tuple[str, ...] = ()
    vllm_runtime_preflight_output_json: str | None = None
    vllm_runtime_preflight_layer_names_json: str | None = None
    sglang_runtime_preflight_output_json: str | None = None
    sglang_runtime_preflight_launch_config_json: str | None = None
    native_probe_factories_output_json: str | None = None
    run_timeout_seconds: int = DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS
    task_max_retries: int = DEFAULT_DATABRICKS_TASK_MAX_RETRIES

    def __post_init__(self) -> None:
        object.__setattr__(self, "expected_backend", _DEFAULT_SERVING_BACKEND(self.expected_backend))
        object.__setattr__(self, "fixture_payload_mode", _DEFAULT_PAYLOAD_MODE(self.fixture_payload_mode))
        if not self.handoff_json:
            raise ValueError("handoff_json must be non-empty")
        if not self.probe_factory:
            raise ValueError("probe_factory must be non-empty")
        if not self.output_json:
            raise ValueError("output_json must be non-empty")
        if not self.runner_python_file:
            raise ValueError("runner_python_file must be non-empty")
        if self.payload_uri is not None and not self.payload_uri:
            raise ValueError("payload_uri must be non-empty when provided")
        if not self.run_name:
            raise ValueError("run_name must be non-empty")
        if type(self.release_safe) is not bool:
            raise ValueError("release_safe must be a boolean")
        if self.release_safe and self.task_key == DEFAULT_DATABRICKS_ENGINE_PROBE_TASK_KEY:
            object.__setattr__(self, "task_key", _default_task_key_for_backend(self.expected_backend))
        if not self.task_key:
            raise ValueError("task_key must be non-empty")
        _validated_databricks_run_timeout_seconds(self.run_timeout_seconds)
        if self.run_timeout_seconds > DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS:
            raise ValueError(
                "run_timeout_seconds exceeds the four-hour engine-probe bound"
            )
        _validated_databricks_task_max_retries(self.task_max_retries)
        if self.wheel_uri is not None and not self.wheel_uri:
            raise ValueError("wheel_uri must be non-empty when provided")
        _DEFAULT_VALIDATE_WHEEL_URIS(self.extra_wheel_uris, field_name="extra_wheel_uris")
        object.__setattr__(self, "extra_wheel_uris", tuple(self.extra_wheel_uris))
        _DEFAULT_VALIDATE_PIP_PACKAGES(self.extra_pip_packages, field_name="extra_pip_packages")
        object.__setattr__(self, "extra_pip_packages", tuple(self.extra_pip_packages))
        if self.engine_version is not None and not self.engine_version:
            raise ValueError("engine_version must be non-empty when provided")
        if self.actions_output_json is not None and not self.actions_output_json:
            raise ValueError("actions_output_json must be non-empty when provided")
        if self.native_probe_delegate_factory is not None and not self.native_probe_delegate_factory:
            raise ValueError("native_probe_delegate_factory must be non-empty when provided")
        if self.fixture_output_dir is not None and not self.fixture_output_dir:
            raise ValueError("fixture_output_dir must be non-empty when provided")
        if self.native_probe_factories_output_json is not None and not self.native_probe_factories_output_json:
            raise ValueError("native_probe_factories_output_json must be non-empty when provided")
        _DEFAULT_DERIVE_FIXTURE_ACTIONS_OUTPUT(self)
        _DEFAULT_DERIVE_VLLM_FIXTURE_RUNTIME_PREFLIGHT_LAYER_NAMES(self, label="engine probe job")
        _DEFAULT_VALIDATE_VLLM_RUNTIME_PREFLIGHT_CONFIG(self, label="engine probe job")
        _DEFAULT_VALIDATE_SGLANG_RUNTIME_PREFLIGHT_CONFIG(self, label="engine probe job")
        if self.fixture_output_dir is not None:
            _DEFAULT_VALIDATE_FIXTURE_OUTPUT_DIR(self.fixture_output_dir)
            _DEFAULT_VALIDATE_FIXTURE_HANDOFF_JSON(
                handoff_json=self.handoff_json,
                fixture_output_dir=self.fixture_output_dir,
            )
            _DEFAULT_VALIDATE_FIXTURE_PAYLOAD_URI(
                payload_uri=self.payload_uri,
                fixture_output_dir=self.fixture_output_dir,
            )
        _DEFAULT_VALIDATE_RUNNER_OUTPUT_PATHS(self, label="engine probe job")
        _DEFAULT_VALIDATE_METADATA_ITEMS(self.metadata)
        object.__setattr__(self, "metadata", tuple(self.metadata))
        _DEFAULT_VALIDATE_KNOWN_NATIVE_DELEGATE_METADATA(
            expected_backend=self.expected_backend,
            native_probe_delegate_factory=self.native_probe_delegate_factory,
            metadata=self.metadata,
            label="engine probe job",
        )
        _DEFAULT_VALIDATE_RELEASE_SAFE_PROBE_JOB(self)
        _DEFAULT_CLUSTER_CONFIG_FROM_ENGINE_PROBE_JOB(self)


def build_databricks_engine_probe_run_submit_payload(config: DatabricksEngineProbeJobConfig) -> dict[str, Any]:
    task: dict[str, Any] = {
        "task_key": config.task_key,
        "timeout_seconds": config.run_timeout_seconds,
        "max_retries": config.task_max_retries,
        "new_cluster": _engine_probe_cluster(config),
        "spark_python_task": {
            "python_file": config.runner_python_file,
            "parameters": _runner_parameters(config),
        },
    }
    task["spark_python_task"]["parameters"].extend(_pip_package_parameters(_engine_probe_pip_packages(config)))
    task["spark_python_task"]["parameters"].extend(
        _pip_override_package_parameters(_engine_probe_pip_override_packages(config))
    )
    task["spark_python_task"]["parameters"].extend(_package_wheel_parameters(config))
    return {
        "run_name": config.run_name,
        "timeout_seconds": config.run_timeout_seconds,
        "tasks": [task],
    }


def build_databricks_engine_probe_matrix_run_submit_payload(
    config: DatabricksEngineProbeMatrixJobConfig,
) -> dict[str, Any]:
    tasks = [
        _engine_probe_task_from_target(config, target)
        for target in config.probe_targets
    ]
    if config.serial_tasks:
        _add_serial_task_dependencies(tasks)
    return {
        "run_name": config.run_name,
        "timeout_seconds": config.run_timeout_seconds,
        "tasks": tasks,
    }


def _add_serial_task_dependencies(tasks: list[dict[str, Any]]) -> None:
    for previous, current in zip(tasks, tasks[1:], strict=False):
        previous_task_key = previous.get("task_key")
        if not isinstance(previous_task_key, str) or not previous_task_key:
            raise ValueError("serial engine-probe tasks require non-empty task_key values")
        current["depends_on"] = [{"task_key": previous_task_key}]


def write_databricks_engine_probe_run_submit_json(
    config: DatabricksEngineProbeJobConfig,
    path: str | Path,
) -> None:
    Path(path).write_text(
        json.dumps(build_databricks_engine_probe_run_submit_payload(config), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_databricks_engine_probe_matrix_run_submit_json(
    config: DatabricksEngineProbeMatrixJobConfig,
    path: str | Path,
) -> None:
    Path(path).write_text(
        json.dumps(build_databricks_engine_probe_matrix_run_submit_payload(config), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def write_databricks_engine_probe_runner_script(path: str | Path) -> None:
    Path(path).write_text(ENGINE_PROBE_RUNNER_SCRIPT, encoding="utf-8")


def _cluster_config_from_engine_probe_job(
    config: DatabricksEngineProbeJobConfig,
) -> DatabricksSingleNodeGPUClusterConfig:
    return DatabricksSingleNodeGPUClusterConfig(
        purpose=DEFAULT_DATABRICKS_ENGINE_PROBE_PURPOSE,
        node_type_id=config.node_type_id,
        spark_version=config.spark_version,
        data_security_mode=config.data_security_mode,
        single_user_name=config.single_user_name,
        availability=config.availability,
        zone_id=config.zone_id,
        custom_tags=config.custom_tags,
    )


def _cluster_config_from_engine_probe_matrix_job(
    config: DatabricksEngineProbeMatrixJobConfig,
) -> DatabricksSingleNodeGPUClusterConfig:
    return DatabricksSingleNodeGPUClusterConfig(
        purpose=DEFAULT_DATABRICKS_ENGINE_PROBE_PURPOSE,
        node_type_id=config.node_type_id,
        spark_version=config.spark_version,
        data_security_mode=config.data_security_mode,
        single_user_name=config.single_user_name,
        availability=config.availability,
        zone_id=config.zone_id,
        custom_tags=config.custom_tags,
    )


def _engine_probe_task_from_target(
    config: DatabricksEngineProbeMatrixJobConfig,
    target: DatabricksEngineProbeTargetConfig,
) -> dict[str, Any]:
    single_config = DatabricksEngineProbeJobConfig(
        handoff_json=target.handoff_json,
        probe_factory=target.probe_factory,
        output_json=target.output_json,
        runner_python_file=config.runner_python_file,
        expected_backend=target.expected_backend,
        payload_uri=target.payload_uri,
        run_name=config.run_name,
        task_key=target.task_key or _default_task_key_for_backend(target.expected_backend),
        run_timeout_seconds=config.run_timeout_seconds,
        task_max_retries=config.task_max_retries,
        node_type_id=config.node_type_id,
        spark_version=config.spark_version,
        data_security_mode=config.data_security_mode,
        single_user_name=config.single_user_name,
        wheel_uri=config.wheel_uri,
        extra_wheel_uris=config.extra_wheel_uris,
        extra_pip_packages=(*config.extra_pip_packages, *target.pip_packages),
        engine_version=target.engine_version,
        allow_non_native_probe=target.allow_non_native_probe,
        metadata=target.metadata,
        release_safe=config.release_safe,
        availability=config.availability,
        zone_id=config.zone_id,
        custom_tags=config.custom_tags,
        actions_output_json=target.actions_output_json,
        native_probe_delegate_factory=target.native_probe_delegate_factory,
        fixture_output_dir=target.fixture_output_dir,
        fixture_payload_mode=target.fixture_payload_mode,
        vllm_runtime_preflight_output_json=target.vllm_runtime_preflight_output_json,
        vllm_runtime_preflight_layer_names_json=target.vllm_runtime_preflight_layer_names_json,
        sglang_runtime_preflight_output_json=target.sglang_runtime_preflight_output_json,
        sglang_runtime_preflight_launch_config_json=target.sglang_runtime_preflight_launch_config_json,
        native_probe_factories_output_json=target.native_probe_factories_output_json,
    )
    return build_databricks_engine_probe_run_submit_payload(single_config)["tasks"][0]


def _engine_probe_cluster(config: DatabricksEngineProbeJobConfig) -> dict[str, Any]:
    cluster = build_single_node_gpu_cluster(_cluster_config_from_engine_probe_job(config))
    spark_env_vars = dict(cluster.get("spark_env_vars", {}))
    if config.native_probe_delegate_factory is not None:
        spark_env_vars[_native_probe_delegate_env_name(config.expected_backend)] = config.native_probe_delegate_factory
    if spark_env_vars:
        cluster["spark_env_vars"] = spark_env_vars
    return cluster


def _runner_parameters(config: DatabricksEngineProbeJobConfig) -> list[str]:
    parameters = [
        "--handoff-json",
        config.handoff_json,
        "--probe-factory",
        config.probe_factory,
        "--output-json",
        config.output_json,
        "--expected-backend",
        config.expected_backend.value,
    ]
    if config.vllm_runtime_preflight_output_json is not None:
        if config.vllm_runtime_preflight_layer_names_json is None:
            raise ValueError(
                "vllm_runtime_preflight_layer_names_json must be set when "
                "vllm_runtime_preflight_output_json is set"
            )
        parameters = [
            "--vllm-runtime-preflight-output-json",
            config.vllm_runtime_preflight_output_json,
            "--vllm-runtime-preflight-layer-names-json",
            config.vllm_runtime_preflight_layer_names_json,
            *parameters,
        ]
    if config.sglang_runtime_preflight_output_json is not None:
        if config.sglang_runtime_preflight_launch_config_json is None:
            raise ValueError(
                "sglang_runtime_preflight_launch_config_json must be set when "
                "sglang_runtime_preflight_output_json is set"
            )
        parameters = [
            "--sglang-runtime-preflight-output-json",
            config.sglang_runtime_preflight_output_json,
            "--sglang-runtime-preflight-launch-config-json",
            config.sglang_runtime_preflight_launch_config_json,
            *parameters,
        ]
    if config.fixture_output_dir is not None:
        parameters = [
            "--fixture-output-dir",
            config.fixture_output_dir,
            "--fixture-backend",
            config.expected_backend.value,
            "--fixture-payload-mode",
            config.fixture_payload_mode.value,
            *parameters,
        ]
    if config.native_probe_factories_output_json is not None:
        parameters = [
            "--native-probe-factories-output-json",
            config.native_probe_factories_output_json,
            *parameters,
        ]
    if config.actions_output_json is not None and not _engine_probe_uses_fixture_actions_output(config):
        parameters.extend(["--actions-output-json", config.actions_output_json])
    if config.payload_uri is not None:
        parameters.extend(["--payload-uri", config.payload_uri])
    if config.engine_version is not None:
        parameters.extend(["--engine-version", config.engine_version])
    if config.allow_non_native_probe:
        parameters.append("--allow-non-native-probe")
    for metadata in config.metadata:
        parameters.extend(["--metadata", metadata])
    return parameters


def _package_wheel_parameters(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeMatrixJobConfig,
) -> list[str]:
    parameters: list[str] = []
    for wheel_uri in _package_wheel_uris(config):
        parameters.extend(["--package-wheel-uri", wheel_uri])
    return parameters


def _pip_package_parameters(pip_packages: Sequence[str]) -> list[str]:
    parameters: list[str] = []
    for pip_package in pip_packages:
        parameters.extend(["--pip-package", pip_package])
    return parameters


def _pip_override_package_parameters(pip_packages: Sequence[str]) -> list[str]:
    parameters: list[str] = []
    for pip_package in pip_packages:
        parameters.extend(["--pip-override-package", pip_package])
    return parameters


def _engine_probe_pip_packages(config: DatabricksEngineProbeJobConfig) -> tuple[str, ...]:
    packages = list(config.extra_pip_packages)
    if config.release_safe and _is_provider_backed_native_probe(config):
        _append_required_pip_packages(
            packages,
            required_packages=_provider_backed_native_probe_runtime_packages(
                config.expected_backend
            ),
            option_name=f"release-safe provider-backed {config.expected_backend.value} engine probe job",
        )
    return tuple(packages)


def _engine_probe_pip_override_packages(
    _config: DatabricksEngineProbeJobConfig,
) -> tuple[str, ...]:
    # The vLLM lock already pins OpenCV; post-lock overrides are forbidden.
    return ()


def _package_wheel_uris(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeMatrixJobConfig,
) -> tuple[str, ...]:
    wheel_uris = []
    if config.wheel_uri is not None:
        wheel_uris.append(config.wheel_uri)
    wheel_uris.extend(config.extra_wheel_uris)
    return tuple(wheel_uris)


def _coerce_probe_target(target: DatabricksEngineProbeTargetConfig) -> DatabricksEngineProbeTargetConfig:
    if isinstance(target, DatabricksEngineProbeTargetConfig):
        return target
    raise TypeError("probe_targets entries must be DatabricksEngineProbeTargetConfig")


def _validate_probe_target_backends(
    targets: Sequence[DatabricksEngineProbeTargetConfig],
    *,
    release_safe: bool,
) -> None:
    backends = tuple(target.expected_backend.value for target in targets)
    duplicate_backends = _duplicates(backends)
    if duplicate_backends:
        raise ValueError(f"probe_targets must not contain duplicate backends: {', '.join(duplicate_backends)}")
    if release_safe and set(backends) != set(REQUIRED_ENGINE_PROBE_BACKENDS):
        required = ", ".join(sorted(REQUIRED_ENGINE_PROBE_BACKENDS))
        observed = ", ".join(sorted(backends)) or "<none>"
        raise ValueError(f"release-safe probe matrix must include exactly required backends {required}; got {observed}")


def _validate_probe_target_task_keys(targets: Sequence[DatabricksEngineProbeTargetConfig]) -> None:
    task_keys = tuple(target.task_key or _default_task_key_for_backend(target.expected_backend) for target in targets)
    duplicate_task_keys = _duplicates(task_keys)
    if duplicate_task_keys:
        raise ValueError(f"probe target task keys must be unique: {', '.join(duplicate_task_keys)}")


def _validate_release_safe_probe_targets(
    targets: Sequence[DatabricksEngineProbeTargetConfig],
    *,
    release_safe: bool,
) -> None:
    if not release_safe:
        return
    for target in targets:
        if target.engine_version is not None:
            raise ValueError("release-safe probe matrix targets must not set engine_version")
        if target.allow_non_native_probe:
            raise ValueError("release-safe probe matrix targets must not allow non-native probes")
        _DEFAULT_VALIDATE_RELEASE_SAFE_ACTIONS_OUTPUT(target, label="engine probe matrix target")
        _DEFAULT_VALIDATE_RELEASE_SAFE_NATIVE_PROBE_FACTORIES_OUTPUT(
            target,
            label="engine probe matrix target",
        )
        _DEFAULT_VALIDATE_RELEASE_SAFE_FIXTURE_PAYLOAD_MODE(target, label="engine probe matrix target")
        _DEFAULT_VALIDATE_RELEASE_SAFE_PROVIDER_BACKED_VLLM_PREFLIGHT(target, label="engine probe matrix target")
        _DEFAULT_VALIDATE_RELEASE_SAFE_SGLANG_RUNTIME_PREFLIGHT(target, label="engine probe matrix target")


def _validate_release_safe_probe_job(config: DatabricksEngineProbeJobConfig) -> None:
    if type(config.release_safe) is not bool:
        raise ValueError("release_safe must be a boolean")
    if not config.release_safe:
        return
    if config.engine_version is not None:
        raise ValueError("release-safe engine probe jobs must not set engine_version")
    if config.allow_non_native_probe:
        raise ValueError("release-safe engine probe jobs must not allow non-native probes")
    _DEFAULT_VALIDATE_RELEASE_SAFE_ACTIONS_OUTPUT(config, label="engine probe job")
    _DEFAULT_VALIDATE_RELEASE_SAFE_NATIVE_PROBE_FACTORIES_OUTPUT(config, label="engine probe job")
    _DEFAULT_VALIDATE_RELEASE_SAFE_FIXTURE_PAYLOAD_MODE(config, label="engine probe job")
    _DEFAULT_VALIDATE_RELEASE_SAFE_PROVIDER_BACKED_VLLM_PREFLIGHT(config, label="engine probe job")
    _DEFAULT_VALIDATE_RELEASE_SAFE_SGLANG_RUNTIME_PREFLIGHT(config, label="engine probe job")


def _validate_release_safe_actions_output(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    if config.actions_output_json is None:
        raise ValueError(
            f"release-safe {label} must set actions_output_json so the Databricks runtime "
            "emits document_kv.engine_kv_connector_actions.v1 diagnostics"
        )


def _validate_release_safe_native_probe_factories_output(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    if config.native_probe_factories_output_json is None:
        raise ValueError(
            f"release-safe {label} must set native_probe_factories_output_json so the Databricks "
            "runtime emits document_kv.native_probe_factories.v1 diagnostics"
        )


def _validate_release_safe_fixture_payload_mode(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    if config.fixture_output_dir is None:
        return
    expected = _native_probe_adapter_payload_mode()
    if config.fixture_payload_mode != expected:
        raise ValueError(
            f"release-safe {label} fixture_payload_mode must be {expected.value!r} "
            "to match the native probe adapter contract"
        )


def _validate_vllm_runtime_preflight_config(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    output_json = config.vllm_runtime_preflight_output_json
    layer_names_json = config.vllm_runtime_preflight_layer_names_json
    if output_json is not None and not output_json:
        raise ValueError(f"{label} vllm_runtime_preflight_output_json must be non-empty when provided")
    if layer_names_json is not None and not layer_names_json:
        raise ValueError(f"{label} vllm_runtime_preflight_layer_names_json must be non-empty when provided")
    if (output_json is None) != (layer_names_json is None):
        raise ValueError(
            f"{label} vLLM runtime preflight requires both "
            "vllm_runtime_preflight_output_json and vllm_runtime_preflight_layer_names_json"
        )
    if output_json is not None and config.expected_backend != ServingBackend.VLLM:
        raise ValueError(f"{label} vLLM runtime preflight is only supported for expected_backend vllm")


def _validate_sglang_runtime_preflight_config(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    output_json = config.sglang_runtime_preflight_output_json
    launch_config_json = config.sglang_runtime_preflight_launch_config_json
    if output_json is not None and not output_json:
        raise ValueError(f"{label} sglang_runtime_preflight_output_json must be non-empty when provided")
    if launch_config_json is not None and not launch_config_json:
        raise ValueError(f"{label} sglang_runtime_preflight_launch_config_json must be non-empty when provided")
    if (output_json is None) != (launch_config_json is None):
        raise ValueError(
            f"{label} SGLang runtime preflight requires both "
            "sglang_runtime_preflight_output_json and sglang_runtime_preflight_launch_config_json"
        )
    if output_json is not None and config.expected_backend != ServingBackend.SGLANG:
        raise ValueError(f"{label} SGLang runtime preflight is only supported for expected_backend sglang")


def _validate_release_safe_provider_backed_vllm_preflight(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    if not _is_provider_backed_vllm_probe(config):
        return
    if config.vllm_runtime_preflight_output_json is None:
        raise ValueError(
            f"release-safe provider-backed vLLM {label} must set "
            "vllm_runtime_preflight_output_json and vllm_runtime_preflight_layer_names_json"
        )


def _validate_release_safe_sglang_runtime_preflight(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    if config.expected_backend != ServingBackend.SGLANG:
        return
    if config.sglang_runtime_preflight_output_json is None:
        raise ValueError(
            f"release-safe SGLang {label} must set "
            "sglang_runtime_preflight_output_json and sglang_runtime_preflight_launch_config_json"
        )


def _is_provider_backed_vllm_probe(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
) -> bool:
    return _is_provider_backed_native_probe(config) and config.expected_backend == ServingBackend.VLLM


def _is_provider_backed_native_probe(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
) -> bool:
    if config.expected_backend not in _PROVIDER_BACKED_NATIVE_PROBE_DELEGATE_FACTORIES:
        return False
    if (
        config.native_probe_delegate_factory
        != _PROVIDER_BACKED_NATIVE_PROBE_DELEGATE_FACTORIES[config.expected_backend]
    ):
        return False
    metadata = _metadata_item_map(config.metadata)
    required_metadata = _PROVIDER_BACKED_NATIVE_PROBE_METADATA[config.expected_backend]
    required_key, _separator, required_value = required_metadata.partition("=")
    return metadata.get(required_key) == required_value


def _default_task_key_for_backend(backend: ServingBackend) -> str:
    return f"{DEFAULT_DATABRICKS_ENGINE_PROBE_TASK_KEY}_{backend.value}"


def _duplicates(values: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    duplicates: list[str] = []
    for value in values:
        if value in seen and value not in duplicates:
            duplicates.append(value)
        seen.add(value)
    return tuple(duplicates)


def _validate_metadata_items(items: Sequence[str]) -> None:
    if any(not _is_metadata_item(item) for item in items):
        raise ValueError("metadata entries must be non-empty KEY=VALUE strings")


def _validate_known_native_delegate_metadata(
    *,
    expected_backend: ServingBackend,
    native_probe_delegate_factory: str | None,
    metadata: Sequence[str],
    label: str,
) -> None:
    validate_known_native_delegate_metadata(
        backend=expected_backend,
        native_probe_delegate_factory=native_probe_delegate_factory,
        metadata=metadata,
        label=label,
        backend_field_label="expected_backend",
    )


def _metadata_item_map(items: Sequence[str]) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for item in items:
        key, _separator, value = item.partition("=")
        metadata[key] = value
    return metadata


def _validate_wheel_uris(items: Sequence[str], *, field_name: str) -> None:
    if isinstance(items, (str, bytes, bytearray)):
        raise TypeError(f"{field_name} must be a sequence of non-empty strings")
    invalid_entries = [item for item in items if not isinstance(item, str) or not item]
    if invalid_entries:
        raise ValueError(f"{field_name} entries must be non-empty strings")


def _validate_pip_packages(items: Sequence[str], *, field_name: str) -> None:
    if isinstance(items, (str, bytes, bytearray)):
        raise TypeError(f"{field_name} must be a sequence of non-empty package specs")
    invalid_entries = [
        item
        for item in items
        if not isinstance(item, str) or not item or item.startswith("-")
    ]
    if invalid_entries:
        raise ValueError(f"{field_name} entries must be non-empty package specs and not pip options")


def _is_metadata_item(item: str) -> bool:
    if not isinstance(item, str) or not item:
        return False
    key, separator, _value = item.partition("=")
    return bool(separator and key)


def _native_probe_delegate_env_name(backend: ServingBackend) -> str:
    if backend == ServingBackend.VLLM:
        return VLLM_NATIVE_PROBE_DELEGATE_ENV
    if backend == ServingBackend.SGLANG:
        return SGLANG_NATIVE_PROBE_DELEGATE_ENV
    raise ValueError(f"Unsupported serving backend {backend!r}")


def _serving_backend(value: ServingBackend | str) -> ServingBackend:
    try:
        return value if isinstance(value, ServingBackend) else ServingBackend(value)
    except ValueError as exc:
        supported = ", ".join(backend.value for backend in ServingBackend)
        raise ValueError(f"expected_backend must be one of: {supported}") from exc


def _payload_mode(value: PayloadMode | str) -> PayloadMode:
    try:
        return value if isinstance(value, PayloadMode) else PayloadMode(value)
    except ValueError as exc:
        supported = ", ".join(mode.value for mode in PayloadMode)
        raise ValueError(f"fixture_payload_mode must be one of: {supported}") from exc


def _native_probe_adapter_payload_mode() -> PayloadMode:
    return _payload_mode(str(native_probe_adapter_contract_to_record()["payload_mode"]))


def _engine_probe_fixture_output_uri(fixture_output_dir: str, filename_key: str) -> str:
    return f"{fixture_output_dir.rstrip('/')}/{DEFAULT_ENGINE_PROBE_FIXTURE_FILENAMES[filename_key]}"


def _engine_probe_fixture_pack_uri(fixture_output_dir: str) -> str:
    return _engine_probe_fixture_output_uri(fixture_output_dir, "pack")


def _engine_probe_fixture_handoff_json(fixture_output_dir: str) -> str:
    return _engine_probe_fixture_output_uri(fixture_output_dir, "handoff")


def _engine_probe_fixture_payload_uri(fixture_output_dir: str) -> str:
    return _engine_probe_fixture_output_uri(fixture_output_dir, "payload")


def _engine_probe_fixture_actions_json(fixture_output_dir: str) -> str:
    return _engine_probe_fixture_output_uri(fixture_output_dir, "actions")


def _engine_probe_fixture_manifest_json(fixture_output_dir: str) -> str:
    return _engine_probe_fixture_output_uri(fixture_output_dir, "manifest")


def _engine_probe_fixture_vllm_layer_names_json(fixture_output_dir: str) -> str:
    return _engine_probe_fixture_output_uri(fixture_output_dir, "vllm_layer_names")


def _derive_vllm_fixture_runtime_preflight_layer_names(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    if (
        config.expected_backend != ServingBackend.VLLM
        or config.fixture_output_dir is None
        or config.vllm_runtime_preflight_output_json is None
    ):
        return
    derived_layer_names_json = _engine_probe_fixture_vllm_layer_names_json(config.fixture_output_dir)
    if config.vllm_runtime_preflight_layer_names_json is None:
        object.__setattr__(config, "vllm_runtime_preflight_layer_names_json", derived_layer_names_json)
        return
    if _same_artifact_path(config.vllm_runtime_preflight_layer_names_json, derived_layer_names_json):
        return
    raise ValueError(
        f"{label} vllm_runtime_preflight_layer_names_json must match the derived fixture layer-name path "
        f"when fixture_output_dir is set: expected {derived_layer_names_json!r}, "
        f"got {config.vllm_runtime_preflight_layer_names_json!r}"
    )


def _derive_fixture_actions_output(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
) -> None:
    if config.fixture_output_dir is None or config.actions_output_json is not None:
        return
    object.__setattr__(
        config,
        "actions_output_json",
        _engine_probe_fixture_actions_json(config.fixture_output_dir),
    )


def _engine_probe_uses_fixture_actions_output(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
) -> bool:
    return (
        config.fixture_output_dir is not None
        and config.actions_output_json is not None
        and _same_artifact_path(config.actions_output_json, _engine_probe_fixture_actions_json(config.fixture_output_dir))
    )


def _validate_runner_output_paths(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
    *,
    label: str,
) -> None:
    output_paths = [
        ("output_json", config.output_json),
    ]
    if config.actions_output_json is not None and not _engine_probe_uses_fixture_actions_output(config):
        output_paths.append(("actions_output_json", config.actions_output_json))
    if config.vllm_runtime_preflight_output_json is not None:
        output_paths.append(("vllm_runtime_preflight_output_json", config.vllm_runtime_preflight_output_json))
    if config.sglang_runtime_preflight_output_json is not None:
        output_paths.append(("sglang_runtime_preflight_output_json", config.sglang_runtime_preflight_output_json))
    if config.native_probe_factories_output_json is not None:
        output_paths.append(("native_probe_factories_output_json", config.native_probe_factories_output_json))
    output_paths.extend(_fixture_output_paths(config))
    labels_by_path: dict[str, list[str]] = {}
    for field_name, path in output_paths:
        labels_by_path.setdefault(_canonical_artifact_path(path), []).append(field_name)
    collisions = {
        path: field_names
        for path, field_names in labels_by_path.items()
        if len(field_names) > 1
    }
    if collisions:
        raise ValueError(f"{label} output paths must be distinct: {collisions}")


def _fixture_output_paths(
    config: DatabricksEngineProbeJobConfig | DatabricksEngineProbeTargetConfig,
) -> list[tuple[str, str]]:
    if config.fixture_output_dir is None:
        return []
    output_paths = [
        ("fixture_pack", _engine_probe_fixture_pack_uri(config.fixture_output_dir)),
        ("fixture_handoff", _engine_probe_fixture_handoff_json(config.fixture_output_dir)),
        ("fixture_payload", _engine_probe_fixture_payload_uri(config.fixture_output_dir)),
        ("fixture_actions", _engine_probe_fixture_actions_json(config.fixture_output_dir)),
        ("fixture_manifest", _engine_probe_fixture_manifest_json(config.fixture_output_dir)),
    ]
    if config.expected_backend == ServingBackend.VLLM:
        output_paths.append(
            (
                "fixture_vllm_layer_names",
                _engine_probe_fixture_vllm_layer_names_json(config.fixture_output_dir),
            )
        )
    return output_paths


def _canonical_artifact_path(path: str) -> str:
    return str(local_path(path).expanduser().resolve(strict=False))


def _same_artifact_path(left: str, right: str) -> bool:
    return _canonical_artifact_path(left) == _canonical_artifact_path(right)


def _validate_fixture_output_dir(fixture_output_dir: str) -> None:
    scheme = _uri_scheme(fixture_output_dir)
    if scheme is not None and scheme not in {"dbfs", "disk", "file", "uc-volume"}:
        raise ValueError(
            "fixture_output_dir URI scheme must be one of dbfs:, disk:, file:, uc-volume:, "
            f"or an absolute/relative local path; got {fixture_output_dir!r}"
        )


def _validate_fixture_handoff_json(*, handoff_json: str, fixture_output_dir: str) -> None:
    expected_handoff_json = _engine_probe_fixture_handoff_json(fixture_output_dir)
    if handoff_json == expected_handoff_json:
        return
    raise ValueError(
        "handoff_json must match the derived fixture handoff path when fixture_output_dir is set: "
        f"expected {expected_handoff_json!r}, got {handoff_json!r}"
    )


def _validate_fixture_payload_uri(*, payload_uri: str | None, fixture_output_dir: str) -> None:
    if payload_uri is None:
        return
    expected_payload_uri = _engine_probe_fixture_payload_uri(fixture_output_dir)
    if payload_uri == expected_payload_uri:
        return
    raise ValueError(
        "payload_uri must match the derived fixture payload path when fixture_output_dir is set: "
        f"expected {expected_payload_uri!r}, got {payload_uri!r}"
    )


def _uri_scheme(uri: str) -> str | None:
    head = uri.split("/", maxsplit=1)[0]
    if ":" not in head:
        return None
    scheme, _separator, _rest = head.partition(":")
    return scheme or None


_DEFAULT_COERCE_PROBE_TARGET = _coerce_probe_target
_DEFAULT_VALIDATE_PROBE_TARGET_BACKENDS = _validate_probe_target_backends
_DEFAULT_VALIDATE_PROBE_TARGET_TASK_KEYS = _validate_probe_target_task_keys
_DEFAULT_VALIDATE_RELEASE_SAFE_PROBE_TARGETS = _validate_release_safe_probe_targets
_DEFAULT_VALIDATE_RELEASE_SAFE_PROBE_JOB = _validate_release_safe_probe_job
_DEFAULT_VALIDATE_VLLM_RUNTIME_PREFLIGHT_CONFIG = _validate_vllm_runtime_preflight_config
_DEFAULT_VALIDATE_RELEASE_SAFE_PROVIDER_BACKED_VLLM_PREFLIGHT = _validate_release_safe_provider_backed_vllm_preflight
_DEFAULT_VALIDATE_RELEASE_SAFE_ACTIONS_OUTPUT = _validate_release_safe_actions_output
_DEFAULT_VALIDATE_RELEASE_SAFE_FIXTURE_PAYLOAD_MODE = _validate_release_safe_fixture_payload_mode
_DEFAULT_VALIDATE_METADATA_ITEMS = _validate_metadata_items
_DEFAULT_VALIDATE_KNOWN_NATIVE_DELEGATE_METADATA = _validate_known_native_delegate_metadata
_DEFAULT_VALIDATE_WHEEL_URIS = _validate_wheel_uris
_DEFAULT_VALIDATE_PIP_PACKAGES = _validate_pip_packages
_DEFAULT_SERVING_BACKEND = _serving_backend
_DEFAULT_DERIVE_VLLM_FIXTURE_RUNTIME_PREFLIGHT_LAYER_NAMES = _derive_vllm_fixture_runtime_preflight_layer_names
_DEFAULT_DERIVE_FIXTURE_ACTIONS_OUTPUT = _derive_fixture_actions_output
_DEFAULT_VALIDATE_RUNNER_OUTPUT_PATHS = _validate_runner_output_paths
_DEFAULT_VALIDATE_SGLANG_RUNTIME_PREFLIGHT_CONFIG = _validate_sglang_runtime_preflight_config
_DEFAULT_VALIDATE_RELEASE_SAFE_SGLANG_RUNTIME_PREFLIGHT = _validate_release_safe_sglang_runtime_preflight
_DEFAULT_VALIDATE_RELEASE_SAFE_NATIVE_PROBE_FACTORIES_OUTPUT = (
    _validate_release_safe_native_probe_factories_output
)
_DEFAULT_CLUSTER_CONFIG_FROM_ENGINE_PROBE_JOB = _cluster_config_from_engine_probe_job
_DEFAULT_CLUSTER_CONFIG_FROM_ENGINE_PROBE_MATRIX_JOB = _cluster_config_from_engine_probe_matrix_job
_DEFAULT_PAYLOAD_MODE = _payload_mode
_DEFAULT_VALIDATE_FIXTURE_OUTPUT_DIR = _validate_fixture_output_dir
_DEFAULT_VALIDATE_FIXTURE_HANDOFF_JSON = _validate_fixture_handoff_json
_DEFAULT_VALIDATE_FIXTURE_PAYLOAD_URI = _validate_fixture_payload_uri


def read_databricks_engine_probe_targets_json(path: str | Path) -> tuple[DatabricksEngineProbeTargetConfig, ...]:
    return read_databricks_engine_probe_targets_file_json(path).probe_targets


def read_databricks_engine_probe_targets_file_json(path: str | Path) -> DatabricksEngineProbeTargetsFile:
    record = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(record, Mapping):
        raise ValueError(f"backend config JSON must be a {ENGINE_PROBE_TARGETS_RECORD_TYPE} object")
    _validate_engine_probe_targets_record_envelope(record)
    release_safe = bool(record.get("release_safe", False))
    raw_targets = record.get(DEFAULT_DATABRICKS_ENGINE_PROBE_BACKEND_CONFIG_KEY)
    if not isinstance(raw_targets, Sequence) or isinstance(raw_targets, (str, bytes, bytearray)) or not raw_targets:
        raise ValueError("backend config JSON must contain a non-empty probes array")
    return DatabricksEngineProbeTargetsFile(
        probe_targets=tuple(
            _probe_target_from_record(raw_target, index=index)
            for index, raw_target in enumerate(raw_targets)
        ),
        release_safe=release_safe,
    )


def _validate_engine_probe_targets_record_envelope(record: Mapping[str, Any]) -> None:
    _reject_unsupported_keys(record, _ENGINE_PROBE_TARGETS_ENVELOPE_KEYS, label="engine probe targets record")
    record_type = record.get("record_type")
    if record_type != ENGINE_PROBE_TARGETS_RECORD_TYPE:
        raise ValueError(f"Unsupported engine probe targets record_type {record_type!r}")
    schema_version = record.get("schema_version")
    if schema_version != ENGINE_PROBE_TARGETS_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported engine probe targets schema_version {schema_version!r}; "
            f"expected {ENGINE_PROBE_TARGETS_SCHEMA_VERSION}"
        )
    release_safe = record.get("release_safe", False)
    if type(release_safe) is not bool:
        raise ValueError("engine probe targets release_safe must be a boolean")


def _probe_target_from_record(record: Any, *, index: int) -> DatabricksEngineProbeTargetConfig:
    if not isinstance(record, Mapping):
        raise ValueError(f"backend config probe {index} must be an object")
    _reject_unsupported_keys(record, _ENGINE_PROBE_TARGET_KEYS, label=f"backend config probe {index}")
    output_json = record.get("output_json", record.get("probe_output_json"))
    allow_non_native_probe = record.get("allow_non_native_probe", False)
    if type(allow_non_native_probe) is not bool:
        raise ValueError(f"backend config probe {index}.allow_non_native_probe must be a boolean")
    metadata = record.get("metadata", ())
    if not isinstance(metadata, Sequence) or isinstance(metadata, (str, bytes, bytearray)):
        raise ValueError(f"backend config probe {index}.metadata must be an array of KEY=VALUE strings")
    pip_packages = record.get("pip_packages", ())
    if not isinstance(pip_packages, Sequence) or isinstance(pip_packages, (str, bytes, bytearray)):
        raise ValueError(f"backend config probe {index}.pip_packages must be an array of package specs")
    return DatabricksEngineProbeTargetConfig(
        expected_backend=record.get("expected_backend", record.get("backend")),
        handoff_json=record.get("handoff_json"),
        probe_factory=record.get("probe_factory"),
        output_json=output_json,
        payload_uri=record.get("payload_uri"),
        task_key=record.get("task_key"),
        engine_version=record.get("engine_version"),
        allow_non_native_probe=allow_non_native_probe,
        metadata=tuple(metadata),
        actions_output_json=record.get("actions_output_json", record.get("connector_actions_output_json")),
        native_probe_delegate_factory=record.get("native_probe_delegate_factory"),
        fixture_output_dir=record.get("fixture_output_dir"),
        fixture_payload_mode=record.get("fixture_payload_mode", PayloadMode.SEGMENTED),
        pip_packages=tuple(pip_packages),
        vllm_runtime_preflight_output_json=record.get("vllm_runtime_preflight_output_json"),
        vllm_runtime_preflight_layer_names_json=record.get("vllm_runtime_preflight_layer_names_json"),
        sglang_runtime_preflight_output_json=record.get("sglang_runtime_preflight_output_json"),
        sglang_runtime_preflight_launch_config_json=record.get("sglang_runtime_preflight_launch_config_json"),
        native_probe_factories_output_json=record.get("native_probe_factories_output_json"),
    )


def _reject_unsupported_keys(record: Mapping[str, Any], allowed_keys: frozenset[str], *, label: str) -> None:
    unsupported = sorted(str(key) for key in record if key not in allowed_keys)
    if unsupported:
        raise ValueError(f"{label} has unsupported keys: {unsupported}")


def _required_single_arg(args: argparse.Namespace, name: str) -> str:
    value = getattr(args, name)
    if not value:
        cli_name = name.replace("_", "-")
        raise ValueError(f"--{cli_name} is required unless --backend-config-json is provided")
    return value


def _provider_backed_native_probe_preset(args: argparse.Namespace) -> ServingBackend | None:
    selected: list[ServingBackend] = []
    if args.provider_backed_vllm_native_probe:
        selected.append(ServingBackend.VLLM)
    if args.provider_backed_sglang_native_probe:
        selected.append(ServingBackend.SGLANG)
    if len(selected) > 1:
        option_names = ", ".join(_PROVIDER_BACKED_NATIVE_PROBE_OPTION_NAMES[backend] for backend in selected)
        raise ValueError(f"provider-backed native probe presets are mutually exclusive: {option_names}")
    return selected[0] if selected else None


def _provider_backed_native_probe_option_name(backend: ServingBackend) -> str:
    return _PROVIDER_BACKED_NATIVE_PROBE_OPTION_NAMES[backend]


def _single_target_arg_with_provider_backed_default(
    args: argparse.Namespace,
    name: str,
    defaults: Mapping[ServingBackend, str],
) -> str:
    value = getattr(args, name)
    preset = _provider_backed_native_probe_preset(args)
    if preset is None:
        return _required_single_arg(args, name)
    default = defaults[preset]
    if value is not None and value != default:
        cli_name = name.replace("_", "-")
        option_name = _provider_backed_native_probe_option_name(preset)
        raise ValueError(
            f"{option_name} sets --{cli_name} to {default!r}; "
            f"got conflicting value {value!r}"
        )
    return default


def _optional_single_target_arg_with_provider_backed_default(
    args: argparse.Namespace,
    name: str,
    defaults: Mapping[ServingBackend, str],
) -> str | None:
    value = getattr(args, name)
    preset = _provider_backed_native_probe_preset(args)
    if preset is None:
        return value
    default = defaults[preset]
    if value is not None and value != default:
        cli_name = name.replace("_", "-")
        option_name = _provider_backed_native_probe_option_name(preset)
        raise ValueError(
            f"{option_name} sets --{cli_name} to {default!r}; "
            f"got conflicting value {value!r}"
        )
    return default


def _single_target_metadata_from_cli(args: argparse.Namespace) -> tuple[str, ...]:
    metadata = list(args.metadata or ())
    preset = _provider_backed_native_probe_preset(args)
    if preset is not None:
        _append_required_metadata(
            metadata,
            required_item=_PROVIDER_BACKED_NATIVE_PROBE_METADATA[preset],
            option_name=_provider_backed_native_probe_option_name(preset),
        )
    return tuple(metadata)


def _append_required_metadata(metadata: list[str], *, required_item: str, option_name: str) -> None:
    required_key, _separator, required_value = required_item.partition("=")
    for item in metadata:
        key, separator, value = item.partition("=")
        if separator and key == required_key:
            if value != required_value:
                raise ValueError(f"{option_name} requires metadata entry {required_item}")
            return
    metadata.append(required_item)


def _single_target_extra_pip_packages_from_cli(args: argparse.Namespace) -> tuple[str, ...]:
    packages = list(args.extra_pip_package or ())
    preset = _provider_backed_native_probe_preset(args)
    if preset is not None:
        _append_required_pip_packages(
            packages,
            required_packages=_provider_backed_native_probe_runtime_packages(preset),
            option_name=_provider_backed_native_probe_option_name(preset),
        )
    return tuple(packages)


def _single_target_extra_wheel_uris_from_cli(args: argparse.Namespace) -> tuple[str, ...]:
    preset = _provider_backed_native_probe_preset(args)
    if preset is not None and args.extra_wheel_uri:
        option_name = _provider_backed_native_probe_option_name(preset)
        raise ValueError(
            f"{option_name} cannot be combined with --extra-wheel-uri; "
            f"the provider-backed {preset.value} adapter modules must come from the Cachet wheel"
        )
    return tuple(args.extra_wheel_uri or ())


def _single_target_engine_version_from_cli(args: argparse.Namespace) -> str | None:
    preset = _provider_backed_native_probe_preset(args)
    if preset is not None and args.engine_version is not None:
        option_name = _provider_backed_native_probe_option_name(preset)
        raise ValueError(f"{option_name} cannot be combined with --engine-version")
    return args.engine_version


def _single_target_allow_non_native_probe_from_cli(args: argparse.Namespace) -> bool:
    preset = _provider_backed_native_probe_preset(args)
    if preset is not None and args.allow_non_native_probe:
        option_name = _provider_backed_native_probe_option_name(preset)
        raise ValueError(f"{option_name} cannot be combined with --allow-non-native-probe")
    return args.allow_non_native_probe


def _single_target_fixture_payload_mode_from_cli(args: argparse.Namespace) -> PayloadMode:
    preset = _provider_backed_native_probe_preset(args)
    if preset is None:
        return args.fixture_payload_mode or PayloadMode.SEGMENTED
    expected = _native_probe_adapter_payload_mode()
    if args.fixture_payload_mode is not None and _payload_mode(args.fixture_payload_mode) != expected:
        option_name = _provider_backed_native_probe_option_name(preset)
        raise ValueError(
            f"{option_name} sets --fixture-payload-mode to {expected.value!r}; "
            f"got conflicting value {args.fixture_payload_mode!r}"
        )
    return expected


def _append_required_pip_packages(
    packages: list[str],
    *,
    required_packages: Sequence[str],
    option_name: str,
) -> None:
    for required_package in required_packages:
        _append_required_pip_package(
            packages,
            required_package=required_package,
            option_name=option_name,
        )


def _append_required_pip_package(packages: list[str], *, required_package: str, option_name: str) -> None:
    required_name = _pip_package_name(required_package)
    for package in packages:
        if _pip_package_name(package) == required_name:
            if package != required_package:
                raise ValueError(f"{option_name} requires pip package {required_package}")
            return
    packages.append(required_package)


def _pip_package_name(package: str) -> str:
    normalized = package.strip()
    name_chars = []
    for char in normalized:
        if char.isalnum() or char in {"-", "_", "."}:
            name_chars.append(char)
            continue
        break
    return "".join(name_chars).replace("_", "-").lower()


def _single_target_handoff_json_from_cli(args: argparse.Namespace) -> str:
    if args.fixture_output_dir is None:
        if args.fixture_payload_mode is not None:
            raise ValueError("--fixture-payload-mode requires --fixture-output-dir")
        return _required_single_arg(args, "handoff_json")
    derived_handoff_json = _engine_probe_fixture_handoff_json(args.fixture_output_dir)
    if args.handoff_json:
        _validate_fixture_handoff_json(
            handoff_json=args.handoff_json,
            fixture_output_dir=args.fixture_output_dir,
        )
        return args.handoff_json
    return derived_handoff_json


def _reject_single_target_args_for_matrix(args: argparse.Namespace) -> None:
    incompatible_values = {
        "handoff-json": args.handoff_json,
        "probe-factory": args.probe_factory,
        "probe-output-json": args.probe_output_json,
        "actions-output-json": args.actions_output_json,
        "expected-backend": args.expected_backend,
        "payload-uri": args.payload_uri,
        "engine-version": args.engine_version,
        "native-probe-delegate-factory": args.native_probe_delegate_factory,
        "fixture-output-dir": args.fixture_output_dir,
        "fixture-payload-mode": args.fixture_payload_mode,
        "vllm-runtime-preflight-output-json": args.vllm_runtime_preflight_output_json,
        "vllm-runtime-preflight-layer-names-json": args.vllm_runtime_preflight_layer_names_json,
        "sglang-runtime-preflight-output-json": args.sglang_runtime_preflight_output_json,
        "sglang-runtime-preflight-launch-config-json": args.sglang_runtime_preflight_launch_config_json,
        "native-probe-factories-output-json": args.native_probe_factories_output_json,
        "task-key": args.task_key,
    }
    provided = [f"--{name}" for name, value in incompatible_values.items() if value]
    if args.allow_non_native_probe:
        provided.append("--allow-non-native-probe")
    if args.metadata:
        provided.append("--metadata")
    if args.extra_pip_package:
        provided.append("--extra-pip-package")
    if args.provider_backed_vllm_native_probe:
        provided.append("--provider-backed-vllm-native-probe")
    if args.provider_backed_sglang_native_probe:
        provided.append("--provider-backed-sglang-native-probe")
    if provided:
        raise ValueError(
            "--backend-config-json cannot be combined with single-target probe options; "
            f"move per-backend values into the backend config JSON: {', '.join(provided)}"
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Emit a Databricks runs/submit payload for a V1 AWS single-node GPU engine probe."
    )
    parser.add_argument("--handoff-json", help="Cluster-visible engine handoff JSON path or URI.")
    parser.add_argument("--probe-factory", help="Dotted native probe factory, e.g. module:factory.")
    parser.add_argument("--probe-output-json", help="Cluster-visible native probe evidence output path.")
    parser.add_argument("--actions-output-json", help="Optional cluster-visible connector actions descriptor output path.")
    parser.add_argument("--runner-python-file", required=True, help="Cluster-visible runner script path or URI.")
    parser.add_argument("--expected-backend", choices=[backend.value for backend in ServingBackend])
    parser.add_argument(
        "--provider-backed-vllm-native-probe",
        action="store_true",
        help=(
            "Single-target shortcut for Cachet's built-in provider-backed vLLM native probe. "
            "Sets the Cachet vLLM probe factory, vLLM delegate factory, required connector "
            "metadata, expected backend vllm, and the pinned vLLM serving dependency profile."
        ),
    )
    parser.add_argument(
        "--provider-backed-sglang-native-probe",
        action="store_true",
        help=(
            "Single-target shortcut for Cachet's built-in provider-backed SGLang HiCache native probe. "
            "Sets the Cachet SGLang probe factory, SGLang delegate factory, required connector "
            "metadata, expected backend sglang, and the pinned SGLang serving dependency profile. "
            "Release-safe jobs still require the SGLang runtime preflight output and launch config sidecar."
        ),
    )
    parser.add_argument(
        "--backend-config-json",
        help=(
            "JSON array, or object with a probes array, describing backend probe targets. "
            "Each target needs expected_backend/backend, handoff_json, probe_factory, "
            "and output_json/probe_output_json."
        ),
    )
    parser.add_argument("--payload-uri", help="Override payload_source.uri from the handoff record.")
    parser.add_argument(
        "--fixture-output-dir",
        help=(
            "Generate a deterministic Qwen3 V1 fixture in this cluster-visible directory before "
            "running a single-target probe. If --handoff-json is omitted, the handoff path is derived from it."
        ),
    )
    parser.add_argument(
        "--fixture-payload-mode",
        choices=[mode.value for mode in PayloadMode],
        help="Fixture payload mode when --fixture-output-dir is provided.",
    )
    parser.add_argument(
        "--vllm-runtime-preflight-output-json",
        help=(
            "Cluster-visible JSON output path for Cachet's strict vLLM runtime preflight. "
            "Required for release-safe provider-backed vLLM native probes."
        ),
    )
    parser.add_argument(
        "--vllm-runtime-preflight-layer-names-json",
        help=(
            "Cluster-visible path, or inline JSON, containing registered vLLM KV cache layer names "
            "for --vllm-runtime-preflight-output-json. When --fixture-output-dir is set for a vLLM "
            "probe, this defaults to the fixture-generated vllm-layer-names.json sidecar."
        ),
    )
    parser.add_argument(
        "--sglang-runtime-preflight-output-json",
        help=(
            "Cluster-visible JSON output path for Cachet's strict SGLang runtime preflight. "
            "Required for release-safe SGLang native probes."
        ),
    )
    parser.add_argument(
        "--sglang-runtime-preflight-launch-config-json",
        help=(
            "Cluster-visible path, or inline JSON, containing the provider-backed SGLang HiCache "
            "launch config for --sglang-runtime-preflight-output-json."
        ),
    )
    parser.add_argument(
        "--native-probe-factories-output-json",
        help=(
            "Cluster-visible JSON output path for document_kv.native_probe_factories.v1 diagnostics "
            "emitted from inside the installed engine runtime. Required for release-safe jobs."
        ),
    )
    parser.add_argument("--run-name", default=DEFAULT_DATABRICKS_ENGINE_PROBE_RUN_NAME)
    parser.add_argument("--task-key")
    parser.add_argument(
        "--run-timeout-seconds",
        type=int,
        default=DEFAULT_DATABRICKS_RUN_TIMEOUT_SECONDS,
    )
    parser.add_argument(
        "--task-max-retries",
        type=int,
        default=DEFAULT_DATABRICKS_TASK_MAX_RETRIES,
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
    parser.add_argument(
        "--extra-wheel-uri",
        action="append",
        help=(
            "Additional cluster-visible custom extension wheel URI to install before the task. "
            "Cachet's built-in vLLM/SGLang adapter modules ship in --wheel-uri. "
            "May be repeated; wheels install after --wheel-uri in argument order."
        ),
    )
    parser.add_argument(
        "--extra-pip-package",
        action="append",
        help=(
            "Additional PyPI package spec to install before local wheels. "
            "In matrix mode, use per-target pip_packages for backend-specific engine stacks."
        ),
    )
    parser.add_argument("--engine-version", help="Fallback engine version for bare-probe or non-native debug probes.")
    parser.add_argument(
        "--native-probe-delegate-factory",
        help=(
            "Backend-native delegate factory to expose through the built-in native probe "
            "factory environment variable on the Databricks cluster."
        ),
    )
    parser.add_argument(
        "--metadata",
        action="append",
        metavar="KEY=VALUE",
        help="Additional string metadata to attach to a single-target probe evidence record.",
    )
    parser.add_argument(
        "--allow-non-native-probe",
        action="store_true",
        help="Pass through to engine-probe debugging mode; release evidence rejects these records.",
    )
    parser.add_argument(
        "--release-safe",
        action="store_true",
        help="Reject debug-only probe options so the generated job stays eligible for release evidence.",
    )
    parser.add_argument(
        "--serial-tasks",
        action="store_true",
        help=(
            "In matrix mode, add task dependencies so backend probes run one after another "
            "instead of requesting multiple GPU clusters at once."
        ),
    )
    parser.add_argument("--output-json", help="Write the runs/submit payload to this path instead of stdout.")
    parser.add_argument("--runner-script-output", help="Write the tiny engine-probe runner script to this path.")
    args = parser.parse_args(argv)

    try:
        if args.backend_config_json:
            _reject_single_target_args_for_matrix(args)
            targets_file = read_databricks_engine_probe_targets_file_json(args.backend_config_json)
            config = DatabricksEngineProbeMatrixJobConfig(
                probe_targets=targets_file.probe_targets,
                runner_python_file=args.runner_python_file,
                run_name=args.run_name,
                run_timeout_seconds=args.run_timeout_seconds,
                task_max_retries=args.task_max_retries,
                node_type_id=databricks_node_type_for_hardware_target(args.hardware_target, args.node_type_id),
                spark_version=args.spark_version,
                data_security_mode=args.data_security_mode,
                single_user_name=args.single_user_name,
                wheel_uri=args.wheel_uri,
                extra_wheel_uris=tuple(args.extra_wheel_uri or ()),
                extra_pip_packages=tuple(args.extra_pip_package or ()),
                release_safe=args.release_safe or targets_file.release_safe,
                serial_tasks=args.serial_tasks,
            )
            payload = build_databricks_engine_probe_matrix_run_submit_payload(config)
        else:
            if args.serial_tasks:
                raise ValueError("--serial-tasks requires --backend-config-json")
            _provider_backed_native_probe_preset(args)
            config = DatabricksEngineProbeJobConfig(
                handoff_json=_single_target_handoff_json_from_cli(args),
                probe_factory=_single_target_arg_with_provider_backed_default(
                    args,
                    "probe_factory",
                    _PROVIDER_BACKED_NATIVE_PROBE_FACTORIES,
                ),
                output_json=_required_single_arg(args, "probe_output_json"),
                runner_python_file=args.runner_python_file,
                expected_backend=_single_target_arg_with_provider_backed_default(
                    args,
                    "expected_backend",
                    {
                        ServingBackend.VLLM: ServingBackend.VLLM.value,
                        ServingBackend.SGLANG: ServingBackend.SGLANG.value,
                    },
                ),
                payload_uri=args.payload_uri,
                run_name=args.run_name,
                task_key=args.task_key or DEFAULT_DATABRICKS_ENGINE_PROBE_TASK_KEY,
                run_timeout_seconds=args.run_timeout_seconds,
                task_max_retries=args.task_max_retries,
                node_type_id=databricks_node_type_for_hardware_target(args.hardware_target, args.node_type_id),
                spark_version=args.spark_version,
                data_security_mode=args.data_security_mode,
                single_user_name=args.single_user_name,
                wheel_uri=args.wheel_uri,
                extra_wheel_uris=_single_target_extra_wheel_uris_from_cli(args),
                extra_pip_packages=_single_target_extra_pip_packages_from_cli(args),
                engine_version=_single_target_engine_version_from_cli(args),
                allow_non_native_probe=_single_target_allow_non_native_probe_from_cli(args),
                metadata=_single_target_metadata_from_cli(args),
                release_safe=args.release_safe,
                actions_output_json=args.actions_output_json,
                native_probe_delegate_factory=_optional_single_target_arg_with_provider_backed_default(
                    args,
                    "native_probe_delegate_factory",
                    _PROVIDER_BACKED_NATIVE_PROBE_DELEGATE_FACTORIES,
                ),
                fixture_output_dir=args.fixture_output_dir,
                fixture_payload_mode=_single_target_fixture_payload_mode_from_cli(args),
                vllm_runtime_preflight_output_json=args.vllm_runtime_preflight_output_json,
                vllm_runtime_preflight_layer_names_json=args.vllm_runtime_preflight_layer_names_json,
                sglang_runtime_preflight_output_json=args.sglang_runtime_preflight_output_json,
                sglang_runtime_preflight_launch_config_json=args.sglang_runtime_preflight_launch_config_json,
                native_probe_factories_output_json=args.native_probe_factories_output_json,
            )
            payload = build_databricks_engine_probe_run_submit_payload(config)
        if args.runner_script_output:
            write_databricks_engine_probe_runner_script(args.runner_script_output)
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
