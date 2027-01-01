import ast
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
from textwrap import dedent
import tomllib

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
MAINTAINER_REFERENCE = REPO_ROOT / "docs" / "release-ops" / "maintainer-reference.md"
MAINTAINER_TOPICS_DIR = REPO_ROOT / "docs" / "release-ops" / "maintainer"
_DYNAMIC_DICT_KEY = object()
GENERATED_OR_TOOLING_DIRS = {
    ".coverage",
    ".git",
    ".hypothesis",
    ".ipynb_checkpoints",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "__pycache__",
    "build",
    "coverage",
    "dist",
    "htmlcov",
}
RENDERED_README_EXEMPT_METADATA_DIRS = {
    Path(".github"),
}
REPOSITORY_TEXT_FILE_SUFFIXES = {
    ".cfg",
    ".ini",
    ".json",
    ".md",
    ".py",
    ".sh",
    ".txt",
    ".toml",
    ".yml",
    ".yaml",
}
REPOSITORY_TEXT_FILE_NAMES = {
    ".env.example",
    ".gitignore",
    "Dockerfile",
    "Makefile",
}
SECRET_PATTERNS = {
    "databricks_pat": re.compile(r"dapi[A-Za-z0-9]{32,}"),
    "github_pat": re.compile(r"gh[pousr]_[A-Za-z0-9_]{30,}"),
    "langsmith_token": re.compile(r"lsv2_pt_[A-Za-z0-9_]{20,}"),
    "openai_api_key": re.compile(r"(?<![A-Za-z0-9])sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "pem_private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}
STABLE_EXACT_VERSION_RE = re.compile(r"^(?:==)?(?:\d+!)?\d+(?:\.\d+)*(?:\.post\d+)?$")
EXACT_REQUIREMENT_RE = re.compile(
    r"^[A-Za-z0-9_.-]+(?:\[[A-Za-z0-9_,.-]+])?==(.*?)(?:;.*)?$"
)
DEPRECATED_TOOL_POETRY_METADATA_KEYS = {
    "authors",
    "classifiers",
    "dependencies",
    "description",
    "extras",
    "keywords",
    "name",
    "readme",
    "scripts",
    "version",
}


def _is_ignored(path: Path) -> bool:
    return any(
        part in GENERATED_OR_TOOLING_DIRS or part.endswith(".egg-info")
        for part in path.parts
    )


def _package_docstring(path: Path) -> str | None:
    init_file = path / "__init__.py"
    if not init_file.exists():
        return None
    module = ast.parse(init_file.read_text(encoding="utf-8"))
    return ast.get_docstring(module)


def _git_known_directories() -> set[Path]:
    """Return tracked and untracked directories so local PR slices document new folders before commit."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    directories = {REPO_ROOT}
    for line in result.stdout.splitlines():
        relative_file = Path(line)
        if not (REPO_ROOT / relative_file).exists():
            continue
        if _is_ignored(relative_file):
            continue
        for relative_parent in relative_file.parents:
            directory = REPO_ROOT / relative_parent
            if directory == REPO_ROOT.parent or _is_ignored(relative_parent):
                continue
            directories.add(directory)
    return directories


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def _literal_dict_key(value: ast.AST | None) -> object:
    if value is None:
        return _DYNAMIC_DICT_KEY
    try:
        literal_key = ast.literal_eval(value)
    except (ValueError, TypeError):
        return _DYNAMIC_DICT_KEY
    try:
        hash(literal_key)
    except TypeError:
        return _DYNAMIC_DICT_KEY
    return literal_key


def _literal_dict_key_entries(
    node: ast.Dict, flattened_dicts: set[int] | None = None
) -> list[tuple[object, int]]:
    entries = []
    for key, value in zip(node.keys, node.values, strict=True):
        if key is None:
            if isinstance(value, ast.Dict):
                if flattened_dicts is not None:
                    flattened_dicts.add(id(value))
                entries.extend(_literal_dict_key_entries(value, flattened_dicts))
            continue
        literal_key = _literal_dict_key(key)
        if literal_key is _DYNAMIC_DICT_KEY:
            continue
        entries.append((literal_key, key.lineno))
    return entries


def _duplicate_literal_dict_keys(path: Path) -> list[str]:
    module = ast.parse(path.read_text(encoding="utf-8"))
    duplicates: list[str] = []
    flattened_dicts: set[int] = set()
    for node in ast.walk(module):
        if not isinstance(node, ast.Dict):
            continue
        if id(node) in flattened_dicts:
            continue
        seen = set()
        for literal_key, line_number in _literal_dict_key_entries(
            node, flattened_dicts
        ):
            if literal_key in seen:
                duplicates.append(
                    f"{_display_path(path)}:{line_number}:{literal_key!r}"
                )
            else:
                seen.add(literal_key)
    return duplicates


def test_repository_directories_have_readme_or_package_docstring():
    missing_docs = []
    for path in sorted(_git_known_directories()):
        relative = path.relative_to(REPO_ROOT)
        if _is_ignored(relative):
            continue
        if relative in RENDERED_README_EXEMPT_METADATA_DIRS:
            continue
        if (path / "README.md").exists() or _package_docstring(path):
            continue
        missing_docs.append(str(relative))

    assert missing_docs == []


def test_governance_directory_scan_skips_notebook_checkpoints():
    assert _is_ignored(
        Path("notebooks/.ipynb_checkpoints/exploration-checkpoint.ipynb")
    )


def test_source_layout_readme_reflects_document_owned_implementation():
    text = (REPO_ROOT / "src" / "README.md").read_text(encoding="utf-8")
    compact_text = " ".join(text.split())

    assert "Cachet, the document KV-cache library" in compact_text
    assert "distribution package is `cachet-kv`" in text
    assert (
        "public product import namespace is the branded `cachet` facade" in compact_text
    )
    assert "`cachet/` is the branded import facade" in text
    assert "`document_kv_cache/` is the canonical implementation namespace" in text
    assert (
        "`vllm_kv_injection/` and `sglang_kv_injection/` are the vendored engine adapter packages"
        in compact_text
    )
    assert "contains the current implementation" not in text


def test_packaged_template_root_readmes_explain_subfolders():
    template_roots = [
        REPO_ROOT / "src" / "document_kv_cache" / "templates",
        REPO_ROOT / "src" / "document_kv_cache" / "templates" / "databricks",
    ]

    for path in template_roots:
        text = (path / "README.md").read_text(encoding="utf-8")
        child_directories = [
            child.name
            for child in sorted(path.iterdir())
            if child.is_dir() and not _is_ignored(child.relative_to(REPO_ROOT))
        ]

        assert "This folder" in text
        assert child_directories
        for child_name in child_directories:
            assert f"`{child_name}/`" in text


def test_document_package_readme_lists_public_modules_and_console_scripts():
    import document_kv_cache

    text = (REPO_ROOT / "src" / "document_kv_cache" / "README.md").read_text(
        encoding="utf-8"
    )
    compact_text = " ".join(text.split())
    package_dir = REPO_ROOT / "src" / "document_kv_cache"
    package_modules = {
        path.stem
        for path in package_dir.glob("*.py")
        if path.stem != "__init__" and not path.stem.startswith("_")
    }
    public_modules = sorted(document_kv_cache._PUBLIC_SUBMODULES)
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    cachet_scripts = sorted(
        name for name in pyproject["project"]["scripts"] if name.startswith("cachet-")
    )

    assert public_modules
    assert set(public_modules) == package_modules
    assert cachet_scripts
    for module_name in public_modules:
        assert f"`{module_name}.py`" in text
    assert "Archived Campaign Modules" in text
    assert "`vllm-0300-campaign-archive`" in text
    for script_name in cachet_scripts:
        assert f"`{script_name}`" in text
    assert "Built `cachet-kv` wheels install exactly the `cachet-*` commands" in text
    assert "`templates/`" in text
    assert "`templates/databricks/`" in text
    assert "canonical implementation package for Cachet" in text
    assert "canonical implementation modules" in text
    assert "Public files in this package define the document-owned classes" in text
    assert "core runtime model layer" in text
    assert "merge-settings" in text
    assert "auto-merge" in text
    assert "merged-branch cleanup" in text
    assert "real wrapper modules" not in text
    assert "byte-identical segmented generation artifacts across SM89 GPUs" not in (
        compact_text
    )


def test_method_docs_keep_custom_scorers_programmatic_and_remote_plans_v1_closed():
    text = (REPO_ROOT / "docs" / "adding-a-kv-method.md").read_text(encoding="utf-8")
    compact_text = " ".join(text.split())

    for required in (
        "versioned `DatasetScorer`",
        "metric function and `prompt_function`",
        "same immutable `DatasetScorerRegistry`",
        "`run_openai_compatible_benchmark`",
        "`generate_benchmark_handoff_bundles`",
        "must share a prompt-template version",
        "remote benchmark-plan CLI remains deliberately V1-closed",
        "explicit programmatic integration rather than a dynamically imported command-line plugin",
    ):
        assert required in compact_text


def test_duplicate_literal_dict_key_scanner_reports_silent_overwrites(tmp_path):
    path = tmp_path / "sample.py"
    path.write_text(
        dedent(
            """
            dynamic = "record_type"
            ok = {
                "record_type": "first",
                dynamic: "ignored",
                "record_type": "second",
                1: "one",
                1: "another",
                **{"spread": "first", "literal_unpack": "first"},
                **dynamic_source,
                "literal_unpack": "second",
                **{"inner_dup": "first", "inner_dup": "second"},
            }
            """
        ),
        encoding="utf-8",
    )

    assert _duplicate_literal_dict_keys(path) == [
        f"{_display_path(path)}:6:'record_type'",
        f"{_display_path(path)}:8:1",
        f"{_display_path(path)}:11:'literal_unpack'",
        f"{_display_path(path)}:12:'inner_dup'",
    ]


def test_python_source_files_do_not_repeat_literal_dict_keys():
    duplicates = []
    for path in sorted((REPO_ROOT / "src").rglob("*.py")) + sorted(
        (REPO_ROOT / "tests").rglob("*.py")
    ):
        relative = path.relative_to(REPO_ROOT)
        if _is_ignored(relative):
            continue
        duplicates.extend(_duplicate_literal_dict_keys(path))

    assert duplicates == []


def test_contributing_doc_is_friendly_to_external_contributors():
    text = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    maintainer_checklist = (
        REPO_ROOT / "docs" / "release-ops" / "maintainer-release-checklist.md"
    ).read_text(encoding="utf-8")
    compact_text = " ".join(text.split())
    compact_maintainer_checklist = " ".join(maintainer_checklist.split())

    assert "You do not need Databricks, GPUs, internal release evidence" in compact_text
    assert "Good First Contributions" in text
    assert "improvements to the local quickstart" in text
    assert "Open An Issue" in text
    assert "Open A Pull Request" in text
    assert "python examples/quickstart_local.py" in text
    assert "pull requests" in text
    assert "what changed and why" in text
    assert "vLLM or SGLang" in compact_text
    assert "custom serving engine" in text
    assert "handoff boundary" in text
    assert "Maintainer-Only Release Gates" in text
    assert (
        "External contributors do not need to produce those artifacts" in compact_text
    )
    assert "Refactor skill" not in text
    assert "GPT-5.5 review" not in text
    assert "Direct pushes to `main`" not in compact_text
    assert (
        "Internal PR workflow gates such as Refactor-skill evidence"
        in compact_maintainer_checklist
    )
    assert "Refactor-skill evidence and model review" in compact_maintainer_checklist


def _markdown_section(text: str, heading: str) -> str:
    start_marker = f"## {heading}"
    start = text.index(start_marker)
    next_heading = text.find("\n## ", start + len(start_marker))
    return text[start:] if next_heading == -1 else text[start:next_heading]


def _first_python_fence_after(text: str, marker: str) -> str:
    start = text.index(marker)
    fence_start = text.index("```python", start)
    code_start = text.index("\n", fence_start) + 1
    fence_end = text.index("```", code_start)
    return text[code_start:fence_end]


def _first_bash_fence_after(text: str, marker: str) -> str:
    start = text.index(marker)
    fence_start = text.index("```bash", start)
    code_start = text.index("\n", fence_start) + 1
    fence_end = text.index("```", code_start)
    return text[code_start:fence_end]


def test_readme_documents_public_landing_page_and_scope():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    compact_text = " ".join(text.split())
    public_intro = text[: text.index("## Where To Go Next")]

    assert text.startswith("# Cachet\n")
    assert 150 <= len(text.splitlines()) <= 300
    for required in (
        "Cachet is a Python package for preparing reusable document KV-cache payloads",
        "Cachet does **not** replace vLLM, SGLang, Transformers, or your inference",
        "## Who It Is For",
        "Use Cachet when you:",
        "Cachet is probably not the right first tool when you:",
        "source document",
        "-> packed KV payloads",
        "pip install cachet-kv",
        "## 10-Minute Local Quickstart",
        "python -m cachet.quickstart_local",
        "python examples/quickstart_local.py",
        "## Minimal API Shape",
        "from cachet import",
        "## Stable User Surface",
        "The stable public import is `cachet`",
    ):
        assert required in text
    for forbidden in (
        "PR evidence",
        "GPT-5.5",
        "branch protection",
        "release bundle",
        "Databricks",
    ):
        assert forbidden not in public_intro
    assert "document-kv-" not in public_intro
    assert "package name on PyPI is owned by an unrelated project" in compact_text


def test_readme_local_quickstart_runs_without_cloud_or_gpu():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    quickstart = _markdown_section(text, "10-Minute Local Quickstart")

    assert "tiny fake KV generator" in quickstart
    assert "python -m cachet.quickstart_local" in quickstart
    assert "python examples/quickstart_local.py" in quickstart
    assert "python quickstart_local.py" not in quickstart
    assert "GPU" in quickstart
    assert "cloud account" in quickstart
    assert "Databricks" not in quickstart

    module_completed = subprocess.run(
        [sys.executable, "-m", "cachet.quickstart_local"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")},
        check=True,
        capture_output=True,
        text=True,
    )
    example_completed = subprocess.run(
        [sys.executable, "examples/quickstart_local.py"],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    for output in (module_completed.stdout, example_completed.stdout):
        assert "generated chunks: 4" in output
        assert "materialized bytes: 340" in output
        assert "engine handle: document-kv://req-local" in output
        assert "engine segments: 3" in output


def test_readme_minimal_api_uses_cachet_public_imports():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    minimal_api = _markdown_section(text, "Minimal API Shape")

    assert "from cachet import" in minimal_api
    assert "document_kv_cache" not in minimal_api
    assert "document-kv-" not in minimal_api
    example = _first_python_fence_after(text, "## Minimal API Shape")
    namespace: dict[str, object] = {}
    exec(compile(example, "README.md", "exec"), namespace)

    document = namespace["document"]
    request = namespace["request"]
    layout = namespace["layout"]
    config = namespace["config"]

    assert document.document_id == "handbook"
    assert request.selected_document_ids == (document.document_id,)
    assert layout.layout_version == "qwen3-v1"
    assert config.layout_version == layout.layout_version
    assert config.storage_layout == layout.storage_layout


def test_maintainer_reference_engine_adapter_handoff_example_uses_public_payload_reader():
    import document_kv_cache

    text = (MAINTAINER_TOPICS_DIR / "serving-engines.md").read_text(encoding="utf-8")
    example = _first_python_fence_after(text, "For engine-specific integration code")
    tree = ast.parse(example)
    document_imports = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "document_kv_cache"
        for alias in node.names
    }

    assert "adapter_storage" not in example
    assert "write_engine_adapter_handoff_bundle(" in example
    assert '.open("wb")' not in example
    assert "payload = read_engine_adapter_payload(" in example
    assert 'expected_bytes=record["payload_source"]["total_bytes"]' in example
    assert document_imports
    missing_exports = sorted(
        name for name in document_imports if not hasattr(document_kv_cache, name)
    )
    assert missing_exports == []


def test_maintainer_reference_benchmark_plan_examples_include_release_actions_sidecars():
    root_text = (MAINTAINER_TOPICS_DIR / "benchmarks.md").read_text(encoding="utf-8")
    compact_root_text = " ".join(root_text.split())
    root_example = _first_bash_fence_after(
        root_text, "To run the V1 benchmark contract"
    )

    assert (
        "--engine-probe-output-json vllm=/data/vllm-engine-probe.json" in root_example
    )
    assert (
        "--engine-probe-actions-output-json vllm=/data/vllm-connector-actions.json"
        in root_example
    )
    assert (
        "--engine-probe-output-json sglang=/data/sglang-engine-probe.json"
        in root_example
    )
    assert (
        "--engine-probe-actions-output-json sglang=/data/sglang-connector-actions.json"
        in root_example
    )
    assert "--release-evidence-output-json /data/release-evidence.json" in root_example

    assert (
        "release evidence must include `--engine-probe-actions-output-json`"
        in compact_root_text
    )
    assert "actions_output_json" in root_text
    assert (
        "native probe and connector-action records already exist" in compact_root_text
    )
    assert "--release-engine-actions-json" in compact_root_text


def test_maintainer_reference_model_profile_example_uses_portable_definition_artifact():
    import document_kv_cache

    text = (MAINTAINER_TOPICS_DIR / "core-library.md").read_text(encoding="utf-8")
    example = _first_python_fence_after(text, "Future Qwen3.5, MiniMax")
    tree = ast.parse(example)
    document_imports = {
        alias.name
        for node in tree.body
        if isinstance(node, ast.ImportFrom) and node.module == "document_kv_cache"
        for alias in node.names
    }

    assert "definition = ModelProfileDefinition(" in example
    assert "with_definition(definition)" in example
    assert "num_kv_heads=1" in example
    assert "Provider/Future-MQA-4B" in example
    assert "future-mqa-profile.json" in example
    assert document_imports
    missing_exports = sorted(
        name for name in document_imports if not hasattr(document_kv_cache, name)
    )
    assert missing_exports == []


def test_project_metadata_uses_cachet_branded_distribution():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    project = pyproject["project"]

    assert project["name"] == "cachet-kv"
    assert "Cachet document KV-cache" in project["description"]
    assert "cachet" in project["keywords"]
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE"]
    assert (
        "License :: OSI Approved :: Apache Software License" in project["classifiers"]
    )


def test_readme_and_root_license_document_apache_2_license():
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    license_section = _markdown_section(readme, "License")

    assert "Apache License 2.0" in license_section
    assert "`LICENSE`" in license_section
    assert license_text.startswith("Apache License\nVersion 2.0, January 2004")
    assert "https://www.apache.org/licenses/" in license_text


def test_project_metadata_exposes_repository_and_issue_urls():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    assert pyproject["project"]["urls"] == {
        "Repository": "https://github.com/puyuanOT/cachet",
        "Issues": "https://github.com/puyuanOT/cachet/issues",
    }


def test_contributing_development_commands_use_public_package_branding():
    text = (REPO_ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")

    assert "python -m cachet.quickstart_local" in text
    assert "python examples/quickstart_local.py" in text
    assert "poetry check --lock" in text
    assert "poetry run pytest -q" in text

def test_readme_avoids_workspace_local_script_references():
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert "../scripts" not in text
    assert "submit_document_kv_v1_benchmark.py" not in text


def test_maintainer_reference_manifest_schema_mentions_storage_layout():
    text = (MAINTAINER_TOPICS_DIR / "core-library.md").read_text(encoding="utf-8")
    logical_model = _markdown_section(text, "Logical Model")
    manifest_start = logical_model.index("Manifest table:")
    fence_start = logical_model.rindex("```text", 0, manifest_start)
    fence_end = logical_model.index("```", manifest_start)
    manifest_table = logical_model[fence_start:fence_end]

    assert "layout_version\n  storage_layout" in manifest_table


def test_maintainer_reference_remaining_work_keeps_serving_boundary_explicit():
    text = MAINTAINER_REFERENCE.read_text(encoding="utf-8")
    remaining_work = _markdown_section(text, "Remaining V1 Work")

    assert "connector action descriptors" in remaining_work
    assert "native engine block managers" in " ".join(remaining_work.lower().split())
    assert "do not add a proprietary scheduler or custom solver" in remaining_work
    assert "Add vLLM and SGLang adapters" not in remaining_work


def test_v1_requirements_matrix_tracks_goal_evidence_and_remaining_gates():
    maintainer_reference = MAINTAINER_REFERENCE.read_text(encoding="utf-8")
    docs_readme = (REPO_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    matrix_text = (REPO_ROOT / "docs" / "v1-requirements-matrix.md").read_text(
        encoding="utf-8"
    )
    remaining_release_gates = _markdown_section(
        matrix_text, "Remaining V1 Release Gates"
    )
    compact_remaining_release_gates = " ".join(remaining_release_gates.split())

    assert "docs/v1-requirements-matrix.md" in maintainer_reference
    assert "v1-requirements-matrix.md" in docs_readme
    assert "release-ops/evidence/dependency-freshness/current/README.md" in docs_readme
    for status in (
        "Implemented",
        "Release-gated",
        "Remaining",
    ):
        assert f"**{status}:**" in matrix_text
    for stale in ("Bundle-refresh pending", "0.27.1", "legacy-v1", "five independent"):
        assert stale not in matrix_text

    for required in (
        "vLLM/SGLang handoff boundary",
        "Memory, Disk, UC Volume, and routed readers",
        "AWS g6/L4",
        "qwen3:4b-instruct",
        "Biography",
        "HotpotQA",
        "MusiQue",
        "NIAH",
        "baseline_prefill",
        "MQA/GQA",
        "KV Packet",
        "Qwen3.5",
        "MiniMax",
        "Model review for each PR",
        "Refactor skill",
        "rendered from the sealed vLLM 0.30.0 campaign records",
        "Quality Benchmark v2",
        "strict release bundle requires the release PR's sidecar",
        "CI does not check other PRs",
    ):
        assert required in matrix_text

    for required_gate in (
        "The complete strict release bundle is the outstanding publication artifact",
        "Build it from source-bound artifacts",
        "PR evidence sidecar",
        "`benchmarks/verify_sealed_records.py` checks them",
    ):
        assert required_gate in compact_remaining_release_gates


def test_native_engine_integration_doc_examples_are_validated():
    text = (REPO_ROOT / "docs" / "native-engine-integration.md").read_text(
        encoding="utf-8"
    )
    docs_readme = (REPO_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    assert "`native-engine-integration.md`" in docs_readme
    assert "docs/native-engine-integration.md" in readme_text
    for required in (
        "# Native Engine Integration",
        "cachet-engine-launch-config build-vllm",
        "cachet-engine-launch-config build-sglang",
        "--payload-cache-max-bytes 8589934592",
        "DocumentKVConnector",
        "DocumentKVHiCacheBackend",
        "vllm_kv_injection.vllm_native_provider:build_document_kv_provider",
        "sglang_kv_injection.sglang_dynamic_backend:build_document_kv_hicache_provider",
        "kv_transfer_params",
        "full logical prompt",
        "For SGLang, the current evidence covers",
        "Validate live decode-time prefix binding",
        "hardware target",
        "no-op providers",
        "in-memory test connectors",
        "aws-g6-l4",
        "g6.8xlarge",
        "aws-g5-a10g",
        "g5.8xlarge",
        "payload-summary",
        "rendered from the published vLLM 0.30.0 campaign report",
        "compatibility evidence only",
        "commit tokens",
    ):
        assert required in text

    example = _first_python_fence_after(text, "Validate launch configs in Python")
    namespace: dict[str, object] = {}
    exec(compile(example, "docs/native-engine-integration.md", "exec"), namespace)

    vllm_launch_config = namespace["vllm_launch_config"]
    sglang_launch_config = namespace["sglang_launch_config"]
    assert isinstance(vllm_launch_config, dict)
    assert isinstance(sglang_launch_config, dict)
    assert vllm_launch_config["kv_connector"] == "DocumentKVConnector"
    assert (
        vllm_launch_config["kv_connector_extra_config"]["document_kv.backend"] == "vllm"
    )
    assert (
        json.loads(sglang_launch_config["hicache_storage_backend_extra_config"])[
            "document_kv.backend"
        ]
        == "sglang"
    )


def test_repository_map_and_evidence_policy_are_documented():
    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    docs_readme = (REPO_ROOT / "docs" / "README.md").read_text(encoding="utf-8")
    repo_map = (REPO_ROOT / "docs" / "repo-map.md").read_text(encoding="utf-8")
    evidence_policy = (REPO_ROOT / "docs" / "evidence-policy.md").read_text(
        encoding="utf-8"
    )
    compact_repo_map = " ".join(repo_map.split())
    compact_evidence_policy = " ".join(evidence_policy.split())

    assert "[`docs/repo-map.md`](docs/repo-map.md)" in root_readme
    assert (
        "`evidence-policy.md` defines which machine-readable records belong"
        in docs_readme
    )
    assert "`release-ops/` keeps maintainer-only release machinery" in docs_readme
    assert "`repo-map.md` is the human navigation map" in docs_readme
    assert "one project and one distribution package" in compact_repo_map
    for required_path in (
        "getting-started.md",
        "concepts.md",
        "production.md",
        "../src/cachet/",
        "../src/document_kv_cache/",
        "../src/vllm_kv_injection/",
        "../src/sglang_kv_injection/",
        "../benchmarks/",
        "release-ops/evidence/",
        "release-ops/maintainer/release-and-governance.md",
        "release-ops/",
        "../databricks/",
        "../databricks-runs/",
    ):
        assert required_path in repo_map
    assert "current benchmark answer" in repo_map
    assert "For release readiness" in repo_map
    for required_boundary in (
        "Human-readable benchmark reports",
        "Durable release-governance records",
        "including the release PR's `document_kv.pr_evidence.v2` sidecar",
        "PR evidence is not committed",
        "Ignored local scratch output only",
        "Never commit credentials",
        "Databricks tokens",
        "raw Jobs API responses",
        "package wheels",
        "generated datasets",
        "repository hygiene",
    ):
        assert required_boundary in compact_evidence_policy
    assert (
        "Keep exploratory run payloads and task status files under ignored `databricks-runs/`"
        in (compact_evidence_policy)
    )
    assert (
        "Clear Databricks single-user principals are private control-plane material"
        in compact_evidence_policy
    )
    assert (
        "must not be copied into committed benchmark evidence"
        in compact_evidence_policy
    )
    assert "only the SHA-256 principal attestation" in compact_evidence_policy


def test_release_ops_doc_classifies_installed_cli_surface():
    release_ops = (REPO_ROOT / "docs" / "release-ops" / "README.md").read_text(
        encoding="utf-8"
    )
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    scripts = pyproject["project"]["scripts"]
    cachet_scripts = sorted(name for name in scripts if name.startswith("cachet-"))

    assert "Stable user commands documented in the beginner path" in release_ops
    assert "`python -m cachet.quickstart_local`" in release_ops
    assert "`cachet-engine-launch-config`" in release_ops
    for script_name in cachet_scripts:
        assert f"`{script_name}`" in release_ops
    assert "Keep maintainer commands out of the first-touch user path" in release_ops


def _sealed_record_checker():
    spec = importlib.util.spec_from_file_location(
        "verify_sealed_records",
        REPO_ROOT / "benchmarks" / "verify_sealed_records.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sealed_record_checker_rejects_tampered_records_and_regions(tmp_path):
    checker = _sealed_record_checker()
    benchmark_copy = tmp_path / "benchmarks"
    shutil.copytree(REPO_ROOT / "benchmarks", benchmark_copy)
    assert checker.verify(benchmark_copy) == []

    rerun_path = benchmark_copy / checker.AUXILIARY_RERUN
    rerun = json.loads(rerun_path.read_text(encoding="utf-8"))
    rerun["schema_version"] = 2
    rerun_path.write_text(
        json.dumps(rerun, allow_nan=False, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    issues = checker.verify(benchmark_copy)
    assert f"{checker.AUXILIARY_RERUN} bytes differ from the sealed record" in issues
    assert f"{checker.AUXILIARY_RERUN} closed_record_sha256 does not recompute" in issues

    shutil.copy2(REPO_ROOT / "benchmarks" / checker.AUXILIARY_RERUN, rerun_path)
    readme_path = benchmark_copy / "README.md"
    readme = readme_path.read_text(encoding="utf-8")
    begin = "<!-- cachet:vllm-0300-quality-v2:begin -->"
    readme_path.write_text(readme.replace(begin, begin + "\nedited", 1), encoding="utf-8")
    assert checker.verify(benchmark_copy) == [
        "README region cachet:vllm-0300-quality-v2 differs from its sealed rendering"
    ]

    readme_path.unlink()
    (benchmark_copy / checker.PUBLICATION_GATE).unlink()
    assert checker.verify(benchmark_copy) == [
        f"{checker.PUBLICATION_GATE} cannot be read: No such file or directory",
        "README.md cannot be read: No such file or directory",
    ]


def test_benchmark_surface_is_exactly_the_published_records():
    from document_kv_cache.quality_v2 import (
        validate_quality_v2_readme_region,
        validate_quality_v2_report_record,
    )

    checker = _sealed_record_checker()
    benchmark_root = REPO_ROOT / "benchmarks"

    def benchmark_tree_snapshot() -> tuple[tuple[str, str], ...]:
        assert stat.S_ISDIR(benchmark_root.lstat().st_mode)
        entries = list(benchmark_root.rglob("*"))
        entry_types: list[tuple[str, str]] = []
        for path in entries:
            relative_path = str(path.relative_to(benchmark_root))
            if "__pycache__" in path.parts:
                continue
            mode = path.lstat().st_mode
            assert not stat.S_ISLNK(mode), relative_path
            if stat.S_ISREG(mode):
                entry_type = "file"
            elif stat.S_ISDIR(mode):
                entry_type = "directory"
            else:
                raise AssertionError(
                    f"unexpected benchmark filesystem entry type: {relative_path}"
                )
            entry_types.append((relative_path, entry_type))
        return tuple(sorted(entry_types))

    initial_tree = benchmark_tree_snapshot()
    byte_snapshots: dict[Path, bytes] = {}

    def stable_read_bytes(path: Path) -> bytes:
        raw = path.read_bytes()
        previous = byte_snapshots.setdefault(path, raw)
        assert raw == previous
        return raw

    def strict_markdown(path: Path) -> str:
        raw = stable_read_bytes(path)
        value = raw.decode("utf-8")
        assert "\r" not in value
        assert "\x00" not in value
        assert value.encode("utf-8") == raw
        return value

    root_readme = strict_markdown(benchmark_root / "README.md")
    strict_markdown(benchmark_root / "appendix" / "README.md")
    compact_root_readme = " ".join(root_readme.split())

    assert checker.verify(benchmark_root) == []
    assert checker.ARCHIVE_TAG == "vllm-0300-campaign-archive"

    report = json.loads(
        stable_read_bytes(benchmark_root / checker.CAMPAIGN_REPORT).decode("utf-8")
    )
    assert f"Status: vLLM {report['engine_version']} campaign published" in root_readme
    benchmark_markdown = "\n".join(
        strict_markdown(benchmark_root / relative_path)
        for relative_path, entry_type in initial_tree
        if entry_type == "file" and relative_path.endswith(".md")
    )
    assert "N/A (0.27.1 campaign pending)" not in benchmark_markdown
    assert "N/A (0.27.1 full evaluation pending)" not in benchmark_markdown
    assert "| Dataset | Governed metric | n |" not in root_readme
    assert "Benchmark Dataset Score Table" not in root_readme
    for unsupported in (
        "KV&nbsp;Packet",
        "CacheBlend",
        "InfoFlow&nbsp;KV",
        "LMCache",
        "Multi connector",
        "LongBench v2",
        "RULER",
        "Packed Q4",
        "Hybrid RAM/disk/Unity Catalog",
        "SGLang",
    ):
        assert unsupported in root_readme
    assert "L40S was the designed sole handoff generator" in compact_root_readme
    assert "served an L4-regenerated bundle" in compact_root_readme

    quality_dir = benchmark_root / "appendix" / "vllm-0300-quality-v2"
    quality_report = json.loads(
        stable_read_bytes(benchmark_root / checker.QUALITY_V2_REPORT).decode("utf-8")
    )
    validate_quality_v2_report_record(quality_report)
    validate_quality_v2_readme_region(root_readme, quality_report)
    assert quality_report["closed_record_sha256"] in strict_markdown(
        quality_dir / "README.md"
    )
    rerun_dir = benchmark_root / "appendix" / "vllm-0300-auxiliary-latency-rerun"
    rerun_record = json.loads(
        stable_read_bytes(benchmark_root / checker.AUXILIARY_RERUN).decode("utf-8")
    )
    assert rerun_record["closed_record_sha256"] in strict_markdown(
        rerun_dir / "README.md"
    )

    unsupported_method_section = _markdown_section(
        root_readme,
        "Unsupported Method Status",
    )
    assert sha256(unsupported_method_section.encode("utf-8")).hexdigest() == (
        "17912cd0920451a88e661b48201e3752aa654ee3c8ada7ba29d99574be2eabbd"
    )
    assert "71.390128 reconciled GPU-hours" in root_readme
    assert "exact 236/98/236 post-migration append-only prefix" in root_readme
    assert "zero active reservations" in root_readme

    expected_files = {
        "README.md",
        "_template/README.md",
        "appendix/README.md",
        "appendix/vllm-0271-publication-v1/README.md",
        "appendix/vllm-0271-publication-v1/benchmark-publication-gate.json",
        "appendix/vllm-0271-publication-v1/campaign-report.json",
        "appendix/vllm-0300-quality-v2/README.md",
        "appendix/vllm-0300-quality-v2/quality-v2-report.json",
        "appendix/vllm-0300-auxiliary-latency-rerun/README.md",
        "appendix/vllm-0300-auxiliary-latency-rerun/auxiliary-latency-rerun.json",
        "appendix/vllm-0300-bf16-quality-v2/README.md",
        "appendix/vllm-0300-bf16-quality-v2/campaign-plan.json",
        "appendix/vllm-0300-bf16-quality-v2/kv-packet-vanilla-paired.json",
        "appendix/vllm-0300-bf16-quality-v2/quality-v2-report-kv-packet.json",
        "appendix/vllm-0300-bf16-quality-v2/quality-v2-report-vanilla.json",
        "appendix/vllm-0300-bf16-quality-v2/verify_bf16_quality_v2.py",
        "appendix/vllm-0300-bf16-latency/README.md",
        "appendix/vllm-0300-bf16-latency/bf16-latency.json",
        "appendix/vllm-0300-bf16-latency/build_latency_inputs.py",
        "appendix/vllm-0300-bf16-latency/campaign-plan.json",
        "appendix/vllm-0300-bf16-latency/verify_bf16_latency.py",
        "appendix/vllm-0300-bf16-latency-8k-pairs/README.md",
        "appendix/vllm-0300-bf16-latency-8k-pairs/bf16-latency-8k-pairs.json",
        "appendix/vllm-0300-bf16-latency-8k-pairs/campaign-plan.json",
        "appendix/vllm-0300-bf16-latency-8k-pairs/same_node_runner.py",
        "appendix/vllm-0300-bf16-latency-8k-pairs/verify_bf16_latency_8k_pairs.py",
        "appendix/vllm-0300-bf16-latency-l40s/README.md",
        "appendix/vllm-0300-bf16-latency-l40s/bf16-latency-l40s.json",
        "appendix/vllm-0300-bf16-latency-l40s/campaign-plan.json",
        "appendix/vllm-0300-bf16-latency-l40s/same_node_runner.py",
        "appendix/vllm-0300-bf16-latency-l40s/verify_bf16_latency_l40s.py",
        "appendix/vllm-0300-l40s-cold-load-probe/README.md",
        "appendix/vllm-0300-l40s-cold-load-probe/cold-load-probe.json",
        "appendix/vllm-0300-l40s-cold-load-probe/cold_load_probe.py",
        "appendix/vllm-0300-l40s-cold-load-probe/verify_cold_load_probe.py",
        "appendix/vllm-0300-l40s-resident-payloads/README.md",
        "appendix/vllm-0300-l40s-resident-payloads/campaign-plan.json",
        "appendix/vllm-0300-l40s-resident-payloads/resident-payloads.json",
        "appendix/vllm-0300-l40s-resident-payloads/same_node_runner.py",
        "appendix/vllm-0300-l40s-resident-payloads/verify_resident_payloads.py",
        "appendix/kv-packet-upstream-reproduction/README.md",
        "appendix/kv-packet-upstream-reproduction/kv-packet-upstream-reproduction.json",
        "appendix/kv-packet-upstream-reproduction/kvp_recorder.py",
        "appendix/kv-packet-upstream-reproduction/kvp_repro_job.py",
        "appendix/kv-packet-upstream-reproduction/verify_reproduction.py",
        "appendix/kv-packet-upstream-complete/README.md",
        "appendix/kv-packet-upstream-complete/kv-packet-upstream-complete.json",
        "appendix/kv-packet-upstream-complete/kvp_recorder.py",
        "appendix/kv-packet-upstream-complete/kvp_repro_job.py",
        "appendix/kv-packet-upstream-complete/verify_complete.py",
        "appendix/kv-packet-quality-v2-canary/README.md",
        "appendix/kv-packet-quality-v2-canary/kv-packet-quality-v2-canary.json",
        "appendix/kv-packet-quality-v2-canary/kvp_canary.py",
        "appendix/kv-packet-quality-v2-canary/kvp_canary_job.py",
        "appendix/kv-packet-quality-v2-canary/verify_canary.py",
        "appendix/kv-packet-vllm-canary/README.md",
        "appendix/kv-packet-vllm-canary/kv-packet-vllm-canary.json",
        "appendix/kv-packet-vllm-canary/verify_vllm_canary.py",
        "appendix/attuner-upstream-reproduction/README.md",
        "appendix/attuner-upstream-reproduction/attuner-upstream-reproduction.json",
        "appendix/attuner-upstream-reproduction/attuner_job.py",
        "appendix/attuner-upstream-reproduction/campaign-plan.json",
        "appendix/attuner-upstream-reproduction/pic_pos_attuner.patch",
        "appendix/attuner-upstream-reproduction/verify_attuner_reproduction.py",
        "appendix/attuner-quality-v2-canary/ATTUNER_LICENSE",
        "appendix/attuner-quality-v2-canary/README.md",
        "appendix/attuner-quality-v2-canary/attuner_cachet.py",
        "appendix/attuner-quality-v2-canary/build_training_data.py",
        "appendix/attuner-quality-v2-canary/campaign-plan.json",
        "appendix/attuner-quality-v2-canary/attuner-quality-v2-canary.json",
        "appendix/attuner-quality-v2-canary/canary_job.py",
        "appendix/attuner-quality-v2-canary/verify_attuner_canary.py",
        "appendix/attuner-vllm-canary/README.md",
        "appendix/attuner-vllm-canary/attuner-vllm-canary.json",
        "appendix/attuner-vllm-canary/campaign-plan.json",
        "appendix/attuner-vllm-canary/verify_attuner_vllm_canary.py",
        "appendix/better-quality/README.md",
        "appendix/better-quality/attuner_training.py",
        "appendix/better-quality/better-quality.json",
        "appendix/better-quality/campaign-plan.json",
        "appendix/better-quality/development_job.py",
        "appendix/better-quality/development_quality.py",
        "appendix/better-quality/kv_packet_training.py",
        "appendix/better-quality/training_inputs.py",
        "appendix/better-quality/verify_better_quality.py",
        "appendix/faster-recompute/README.md",
        "appendix/faster-recompute/campaign-plan.json",
        "appendix/faster-recompute/recompute-profile-second.json",
        "appendix/faster-recompute/recompute-profile.json",
        "appendix/faster-recompute/recompute_profile.py",
        "appendix/faster-loading/README.md",
        "appendix/faster-loading/campaign-plan.json",
        "appendix/faster-loading/development_inputs.py",
        "appendix/faster-loading/faster-loading.json",
        "appendix/faster-loading/int8_job.py",
        "appendix/faster-loading/int8_quality.py",
        "appendix/faster-loading/loader-profile.json",
        "appendix/faster-loading/loader_passes.py",
        "appendix/faster-loading/loader_profile.py",
        "appendix/faster-loading/verify_faster_loading.py",
        "appendix/paper-parity/README.md",
        "appendix/paper-parity/attuner_retrain_job.py",
        "appendix/paper-parity/campaign-plan.json",
        "appendix/paper-parity/gap_inputs.py",
        "appendix/paper-parity/paper-parity.json",
        "appendix/paper-parity/paper_inputs.py",
        "appendix/paper-parity/parity_job.py",
        "appendix/paper-parity/score_paper_answers.py",
        "appendix/paper-parity/serve_paper_prompts.py",
        "appendix/paper-parity/verify_paper_parity.py",
        "appendix/final-rerun/README.md",
        "appendix/final-rerun/campaign-plan.json",
        "appendix/final-rerun/verify_final_rerun.py",
        "appendix/final-method-comparison/README.md",
        "appendix/final-method-comparison/campaign-plan.json",
        "appendix/final-method-comparison/comparison_runner.py",
        "appendix/final-method-comparison/latency.json",
        "appendix/final-method-comparison/quality-v2-report-infoflow-kv.json",
        "appendix/final-method-comparison/quality.json",
        "appendix/final-method-comparison/verify_final_comparison.py",
        "appendix/infoflow-kv-upstream-reproduction/README.md",
        "appendix/infoflow-kv-upstream-reproduction/campaign-plan.json",
        "appendix/infoflow-kv-upstream-reproduction/infoflow-kv-upstream-reproduction.json",
        "appendix/infoflow-kv-upstream-reproduction/infoflow_job.py",
        "appendix/infoflow-kv-upstream-reproduction/qwen3_4b_instruct.patch",
        "appendix/infoflow-kv-upstream-reproduction/verify_infoflow_reproduction.py",
        "appendix/infoflow-kv-vllm-canary/README.md",
        "appendix/infoflow-kv-vllm-canary/campaign-plan.json",
        "appendix/infoflow-kv-vllm-canary/engine_validation.py",
        "appendix/infoflow-kv-vllm-canary/infoflow-kv-vllm-canary.json",
        "appendix/infoflow-kv-vllm-canary/prepare_upstream_inputs.py",
        "appendix/infoflow-kv-vllm-canary/upstream_reference.py",
        "appendix/infoflow-kv-vllm-canary/validation_job.py",
        "appendix/infoflow-kv-vllm-canary/verify_infoflow_vllm_canary.py",
        "verify_sealed_records.py",
    }
    expected_directories = {
        "_template",
        "appendix",
        "appendix/vllm-0271-publication-v1",
        "appendix/vllm-0300-quality-v2",
        "appendix/vllm-0300-auxiliary-latency-rerun",
        "appendix/vllm-0300-bf16-quality-v2",
        "appendix/vllm-0300-bf16-latency",
        "appendix/vllm-0300-bf16-latency-8k-pairs",
        "appendix/vllm-0300-bf16-latency-l40s",
        "appendix/vllm-0300-l40s-cold-load-probe",
        "appendix/vllm-0300-l40s-resident-payloads",
        "appendix/kv-packet-upstream-reproduction",
        "appendix/kv-packet-upstream-complete",
        "appendix/kv-packet-quality-v2-canary",
        "appendix/kv-packet-vllm-canary",
        "appendix/attuner-upstream-reproduction",
        "appendix/attuner-quality-v2-canary",
        "appendix/attuner-vllm-canary",
        "appendix/better-quality",
        "appendix/faster-recompute",
        "appendix/faster-loading",
        "appendix/final-method-comparison",
        "appendix/final-rerun",
        "appendix/paper-parity",
        "appendix/infoflow-kv-upstream-reproduction",
        "appendix/infoflow-kv-vllm-canary",
    }
    assert {
        relative_path
        for relative_path, entry_type in initial_tree
        if entry_type == "file"
    } == expected_files
    assert {
        relative_path
        for relative_path, entry_type in initial_tree
        if entry_type == "directory"
    } == expected_directories
    for path, expected_bytes in byte_snapshots.items():
        assert path.read_bytes() == expected_bytes
    assert benchmark_tree_snapshot() == initial_tree


def test_maintainer_reference_release_bundle_documents_artifact_validation_contracts():
    text = (MAINTAINER_TOPICS_DIR / "release-and-governance.md").read_text(
        encoding="utf-8"
    )
    compact_text = " ".join(text.split())
    remaining_v1_work = _markdown_section(
        MAINTAINER_REFERENCE.read_text(encoding="utf-8"), "Remaining V1 Work"
    )
    maintainer_doc_paths = [MAINTAINER_REFERENCE, *sorted(MAINTAINER_TOPICS_DIR.glob("*.md"))]
    compact_remaining_v1_work = " ".join(remaining_v1_work.split())
    stale_release_blockers = (
        "no-governance",
        "21 artifacts",
        "34 artifacts",
        "allow_auto_merge=false",
        "repository as private",
        "repository visibility as private",
        "still requires the GitHub governance sidecar",
        "still needs to be bundled before publication",
        "previous g5-enriched strict bundle",
        "next complete bundle refresh",
        "PR #427 evidence sidecar",
        "426398182137665",
        "315109189523858",
        "cachet_vllm_hot_payload_9ec0657_20260623_053557_repeat3_cache8g_current_main",
        "cachet_vllm_hot_payload_g5_01a6147_20260623_125720_repeat3_cache8g_current_main",
        "Re-run the packaged SGLang smoke runner on L4",
    )
    compact_databricks_topic = " ".join(
        (MAINTAINER_TOPICS_DIR / "databricks.md").read_text(encoding="utf-8").split()
    )

    assert "package name/version for wheel artifacts" in compact_text
    assert "records the normalized package name and package version" in compact_text
    assert (
        "current project version from `pyproject.toml` or installed package metadata"
        in compact_text
    )
    assert "free of active task keys" in compact_text
    assert "task summaries carry non-empty `purpose` tags" in compact_text
    assert "summary arrays match the task summaries" in compact_text
    assert "V1 requirements matrix" in compact_text
    assert "--compatibility-databricks-run-status-json" in compact_text
    pr_evidence_section = _markdown_section(text, "PR Evidence")
    for pr_evidence_flag in (
        "cachet-pr-evidence",
        "--pull-request-number",
        "--pull-request-url",
        "--refactor-skill-applied",
        "--review-model",
        "--review-completed",
        "--output-json pr-evidence.json",
    ):
        assert pr_evidence_flag in pr_evidence_section
    assert "it is a bundle input, not a committed file" in " ".join(
        pr_evidence_section.split()
    )
    assert "--data @.github/main-branch-protection.json" in text
    assert "/repos/OWNER/cachet/branches/main/protection" in text
    assert "private-repository branch protection" in text
    assert "direct pushes to `main` remain a process violation" in compact_text
    assert "squash or rebase merging enabled" in compact_text
    assert "enable GitHub auto-merge" in compact_text
    assert "delete head branches after merge" in compact_text
    assert "on A10G on 2026-11-18 (`621605817274575`)" in compact_databricks_topic
    assert "on L4 on 2026-11-19 (`274263423127999`)" in compact_databricks_topic
    assert "new strict release bundle exclusively from source-bound artifacts" in (
        compact_remaining_v1_work
    )
    assert "Native engine block managers remain owned by vLLM" in (
        compact_remaining_v1_work
    )
    assert "Current governance evidence is green" in compact_remaining_v1_work
    assert len(maintainer_doc_paths) > 1
    for path in maintainer_doc_paths:
        maintainer_doc = path.read_text(encoding="utf-8")
        for stale_blocker in stale_release_blockers:
            assert stale_blocker not in maintainer_doc, path.name


def test_maintainer_reference_native_probe_diagnostics_include_serving_environment_profile():
    text = (MAINTAINER_TOPICS_DIR / "serving-engines.md").read_text(encoding="utf-8")
    serving_handoff = _markdown_section(text, "Serving Engine Handoff")
    compact_serving_handoff = " ".join(serving_handoff.split())

    assert "builtin_native_probe_factories_to_record()" in serving_handoff
    assert "ServingEngineConnector" in serving_handoff
    assert "prepare_and_submit_to_engine(" in serving_handoff
    assert "cachet-serving-env" in serving_handoff
    assert "cachet-native-probe-factories" in serving_handoff
    assert "fail closed" in compact_serving_handoff
    assert "pinned isolated serving-environment profile" in compact_serving_handoff
    assert (
        "target engine versions and dependency constraints" in compact_serving_handoff
    )
    assert "EngineKVInjectionPlan" in serving_handoff
    assert "layout-derived byte totals, block totals" in serving_handoff
    assert "before native block-manager calls" in compact_serving_handoff


def test_maintainer_reference_workflow_api_shows_single_text_document_helper():
    text = (MAINTAINER_TOPICS_DIR / "core-library.md").read_text(encoding="utf-8")
    storage_backends = _markdown_section(text, "Storage Backends")
    workflow_api = _markdown_section(text, "Workflow API")

    assert "MemoryRangeReader" in storage_backends
    assert "memory:" in storage_backends
    assert "SourceDocument.from_text(" in workflow_api
    assert "DocumentKVWorkflow.with_storage(" in workflow_api
    assert "DocumentKVRequest.for_text_document(" in workflow_api
    assert "memory:" in workflow_api
    assert "SourceDocument.from_texts(" in workflow_api
    assert "static_chunk_metadata=" in workflow_api
    assert "chunk_metadata=" in workflow_api
    assert "DocumentKVRequest.for_document_chunks(" in workflow_api
    assert "DocumentKVRequest.for_document_selection(" in workflow_api
    assert 'document_id="doc-a"' in workflow_api


def test_pull_request_template_is_public_contributor_friendly():
    text = (REPO_ROOT / ".github" / "pull_request_template.md").read_text(
        encoding="utf-8"
    )

    for required in (
        "# What Changed",
        "# Why",
        "# Scope",
        "Name the touched boundaries",
        "# Verification",
        "# Contributor Checklist",
        "# Maintainer Notes",
        "Every new folder has a README or package docstring",
        "no proprietary scheduler or custom solver",
        "no-cache prefill baseline",
    ):
        assert required in text
    assert "Refactor Skill Evidence" not in text
    assert "GPT-5.5 Review Evidence" not in text


def test_github_main_branch_protection_payload_requires_pull_request_and_ci():
    payload = json.loads(
        (REPO_ROOT / ".github" / "main-branch-protection.json").read_text(
            encoding="utf-8"
        )
    )
    ci_text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(
        encoding="utf-8"
    )
    ci_job_names = re.findall(r"^    name: (.+)$", ci_text, flags=re.MULTILINE)

    assert ci_job_names == [
        "Test and build (Python ${{ matrix.python-version }})",
        "Test and build",
    ]
    assert len(ci_job_names) == len(set(ci_job_names))
    assert payload["enforce_admins"] is True
    assert payload["required_linear_history"] is True
    assert payload["required_conversation_resolution"] is True
    assert payload["allow_force_pushes"] is False
    assert payload["allow_deletions"] is False
    assert payload["restrictions"] is None
    assert payload["required_status_checks"] == {
        "strict": True,
        "contexts": ["Test and build"],
    }
    assert payload["required_pull_request_reviews"] == {
        "dismiss_stale_reviews": True,
        "require_code_owner_reviews": False,
        "require_last_push_approval": False,
        "required_approving_review_count": 0,
    }


def test_github_metadata_folder_does_not_override_public_front_door():
    assert not (REPO_ROOT / ".github" / "README.md").exists()

    root_readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    workflow_readme = (REPO_ROOT / ".github" / "workflows" / "README.md").read_text(
        encoding="utf-8"
    )
    issue_template_readme = (
        REPO_ROOT / ".github" / "ISSUE_TEMPLATE" / "README.md"
    ).read_text(encoding="utf-8")

    assert "# Cachet" in root_readme
    assert "pip install cachet-kv" in root_readme
    assert "examples/quickstart_local.py" in root_readme
    assert "GitHub Workflows" in workflow_readme
    assert "Issue Templates" in issue_template_readme


def test_github_ci_workflow_runs_pr_quality_gate():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    for required in (
        "pull_request:",
        "push:",
        "branches:",
        "- main",
        "permissions:",
        "contents: read",
        "actions/checkout@v6",
        "actions/setup-python@v6",
        'python-version: ["3.11", "3.12"]',
        "python-version: ${{ matrix.python-version }}",
    ):
        assert required in text

    run_commands = [
        line.split("run:", maxsplit=1)[1].strip()
        for line in text.splitlines()
        if line.lstrip().startswith("run: ")
        and line.split("run:", maxsplit=1)[1].strip() != "|"
    ]
    assert run_commands == [
        "python -m pip install poetry==2.4.1",
        "poetry check",
        "poetry check --lock",
        "poetry install --dry-run",
        "poetry install --dry-run --extras databricks --extras test",
        "poetry install -E test",
        "poetry run python -m pip install torch==2.12.1 --index-url https://download.pytorch.org/whl/cpu",
        ">-",
        ">-",
        "poetry run pytest -q",
        "poetry build",
        'test "${{ needs.test.result }}" = "success"',
    ]
    assert "poetry run ruff check" in text
    assert "poetry run mypy" in text
    assert "src/document_kv_cache/reference_method.py" in text


def test_github_ci_workflow_verifies_installed_console_scripts():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")

    assert "Verify console script entry points" in text
    assert (
        'tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))["project"]["scripts"]'
        in text
    )
    assert "for script_name in sorted(scripts):" in text
    assert "shutil.which(script_name)" in text
    assert "subprocess.run(" in text
    assert '[script_path, "--help"]' in text


def test_github_ci_workflow_smokes_built_wheel_imports():
    text = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    workflow_readme = (REPO_ROOT / ".github" / "workflows" / "README.md").read_text(
        encoding="utf-8"
    )
    compact_workflow_readme = " ".join(workflow_readme.split())

    assert "Verify PEP 517 wheel build" in text
    assert "python -m venv /tmp/cachet-pep517-wheel" in text
    assert "/tmp/cachet-pep517-wheel/bin/python -m pip wheel . --no-deps" in text
    assert 'Path("/tmp/cachet-pep517-wheelhouse").glob("cachet_kv-*.whl")' in text
    assert "Verify built wheel metadata" in text
    assert 'Path("dist").glob("cachet_kv-*.whl")' in text
    assert "def read_dist_info(archive, filename):" in text
    assert "assert len(roots) == 1" in text
    assert 'archive.read(f"{roots.pop()}/{filename}").decode("utf-8")' in text
    assert re.search(r"document_kv_cache-[^/\"']+\.dist-info/", text) is None
    assert "Requires-Python: >=3.11,<4.0" in text
    assert "Requires-Dist: packaging (==26.3)" in text
    assert "Tag: py3-none-any" in text
    assert "cachet-benchmark-plan=cachet.benchmark_plan:main" in text
    assert "cachet-pr-evidence=cachet.pr_evidence:main" in text
    assert "Verify built wheel import smoke" in text
    assert "python -m venv /tmp/cachet-wheel-smoke" in text
    assert (
        "/tmp/cachet-wheel-smoke/bin/python -m pip install dist/cachet_kv-*.whl" in text
    )
    assert "import cachet" in text
    assert "import document_kv_cache" in text
    assert "cachet.__all__ == document_kv_cache.__all__" in text
    assert "assert cachet.storage is document_kv_cache.storage" in text
    assert "/tmp/cachet-wheel-smoke/bin/cachet-pr-evidence --help >/dev/null" in text
    assert "clean PEP 517 wheel build" in compact_workflow_readme
    assert "build with Cachet metadata" in compact_workflow_readme
    assert "verify the built wheel metadata" in compact_workflow_readme
    assert "built wheel into a fresh venv" in compact_workflow_readme
    assert "`cachet` and `document_kv_cache`" in compact_workflow_readme


def test_gitignore_blocks_local_secrets_and_generated_artifacts():
    ignored = set((REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines())

    for required in (
        ".env",
        ".env.*",
        "!.env.example",
        ".envrc",
        "*.pem",
        "*.key",
        "*.secret",
        "*.secrets",
        "*.log",
        "*.tmp",
        ".coverage",
        ".ipynb_checkpoints/",
        "htmlcov/",
        ".ruff_cache/",
        ".hypothesis/",
        "dist/",
        "build/",
        "*.egg-info/",
    ):
        assert required in ignored


def test_gitignore_secret_patterns_work_with_git_check_ignore():
    candidate_paths = [
        ".env",
        ".env.local",
        ".envrc",
        "local.pem",
        "service.key",
        "openai.secret",
        "databricks.secrets",
        "logs/run.log",
        "tmp/output.tmp",
        ".coverage",
        ".ipynb_checkpoints/exploration-checkpoint.ipynb",
        "notebooks/.ipynb_checkpoints/databricks-checkpoint.ipynb",
        "htmlcov/index.html",
        ".ruff_cache/state",
        ".hypothesis/examples",
        "dist/package.whl",
        "build/temp.txt",
        "pkg.egg-info/PKG-INFO",
    ]
    completed = subprocess.run(
        ["git", "check-ignore", "--stdin"],
        input="\n".join(candidate_paths) + "\n",
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )

    assert completed.stdout.splitlines() == candidate_paths


def test_repository_text_files_do_not_contain_committed_credentials():
    findings: list[str] = []

    for path in _iter_repository_text_files():
        text = path.read_text(encoding="utf-8")
        relative_path = path.relative_to(REPO_ROOT).as_posix()
        for secret_name, pattern in SECRET_PATTERNS.items():
            for match in pattern.finditer(text):
                line_number = text.count("\n", 0, match.start()) + 1
                findings.append(f"{relative_path}:{line_number} matched {secret_name}")

    assert findings == []


def test_secret_patterns_match_representative_credential_shapes():
    samples = {
        "databricks_pat": "dapi" + ("a" * 32),
        "github_pat": "ghp_" + ("A" * 36),
        "langsmith_token": "lsv2_pt_" + ("a" * 24),
        "openai_api_key": "sk-" + "proj-" + ("A" * 28),
        "pem_private_key": "-----BEGIN " + "PRIVATE KEY-----",
    }

    for secret_name, sample in samples.items():
        assert SECRET_PATTERNS[secret_name].search(sample)


def _is_exact_stable_version_pin(version: str) -> bool:
    return STABLE_EXACT_VERSION_RE.fullmatch(version) is not None


def _dependency_version(spec: object) -> str:
    if isinstance(spec, str):
        return spec
    if isinstance(spec, dict) and isinstance(spec.get("version"), str):
        return spec["version"]
    raise AssertionError(f"Dependency spec must include an exact version: {spec!r}")


def _iter_repository_text_files():
    for path in sorted(REPO_ROOT.rglob("*")):
        relative_parts = path.relative_to(REPO_ROOT).parts
        if any(part in GENERATED_OR_TOOLING_DIRS for part in relative_parts):
            continue
        if not path.is_file():
            continue
        if (
            path.name in REPOSITORY_TEXT_FILE_NAMES
            or path.suffix in REPOSITORY_TEXT_FILE_SUFFIXES
        ):
            yield path


def _requirement_name(requirement: str) -> str:
    return re.split(r"[\[<>=~!;,\s]", requirement, maxsplit=1)[0]


def _requirement_version(requirement: str) -> str:
    match = EXACT_REQUIREMENT_RE.fullmatch(requirement)
    if match is None:
        raise AssertionError(f"Requirement must use an exact == pin: {requirement!r}")
    return f"=={match.group(1)}"


def _collect_poetry_dependency_versions(pyproject: dict) -> dict[str, str]:
    dependency_versions = {}
    assert "dependency-groups" not in pyproject, (
        "Use [tool.poetry.group.*.dependencies] for dependency groups"
    )

    poetry_core_requirements = [
        requirement
        for requirement in pyproject["build-system"]["requires"]
        if _requirement_name(requirement) == "poetry-core"
    ]
    assert len(poetry_core_requirements) == 1
    dependency_versions["build-system.poetry-core"] = _requirement_version(
        poetry_core_requirements[0]
    )

    poetry_config = pyproject["tool"]["poetry"]
    project_config = pyproject["project"]
    assert {"name", "version", "description", "authors"} <= set(project_config)
    deprecated_keys = DEPRECATED_TOOL_POETRY_METADATA_KEYS & set(poetry_config)
    assert deprecated_keys == set(), (
        f"Move deprecated [tool.poetry] keys to [project]: {sorted(deprecated_keys)}"
    )
    assert "dev-dependencies" not in poetry_config, (
        "[tool.poetry.dev-dependencies] is deprecated; use [tool.poetry.group.*.dependencies]"
    )

    for requirement in project_config.get("dependencies", ()):
        dependency_versions[
            f"project.dependencies.{_requirement_name(requirement)}"
        ] = _requirement_version(requirement)
    for extra_name, requirements in project_config.get(
        "optional-dependencies", {}
    ).items():
        for requirement in requirements:
            dependency_versions[
                f"project.optional-dependencies.{extra_name}.{_requirement_name(requirement)}"
            ] = _requirement_version(requirement)

    dependency_tables = []
    dependency_tables.extend(
        (
            f"tool.poetry.group.{group_name}.dependencies",
            group_config.get("dependencies", {}),
        )
        for group_name, group_config in poetry_config.get("group", {}).items()
    )
    for table_name, dependencies in dependency_tables:
        for name, spec in dependencies.items():
            if name == "python":
                continue
            dependency_versions[f"{table_name}.{name}"] = _dependency_version(spec)
    return dependency_versions


def test_exact_stable_version_pin_helper_rejects_ranges_and_prereleases():
    assert _is_exact_stable_version_pin("1.2.3")
    assert _is_exact_stable_version_pin("==1.2.3")
    assert _is_exact_stable_version_pin("1.2.3.post1")
    assert _is_exact_stable_version_pin("1!2.0.0")

    for version in (
        "^1.2.3",
        ">=1.2.3",
        "1.2.3rc1",
        "1.2.3.dev0",
        "1.2.3+local",
        "1.2.3, <2",
    ):
        assert not _is_exact_stable_version_pin(version)


def test_poetry_dependency_collection_requires_build_backend_and_groups():
    pyproject = {
        "build-system": {"requires": ["poetry-core==2.4.1"]},
        "project": {
            "name": "example-package",
            "version": "1.2.3",
            "description": "Example package.",
            "authors": [{"name": "Example Team"}],
            "dependencies": ["requests==2.34.2"],
            "optional-dependencies": {
                "databricks": ["databricks-sdk==0.118.0"],
            },
        },
        "tool": {
            "poetry": {
                "packages": [],
                "group": {
                    "dev": {
                        "dependencies": {
                            "ruff": "^0.8",
                        },
                    },
                },
            },
        },
    }

    assert _collect_poetry_dependency_versions(pyproject) == {
        "build-system.poetry-core": "==2.4.1",
        "project.dependencies.requests": "==2.34.2",
        "project.optional-dependencies.databricks.databricks-sdk": "==0.118.0",
        "tool.poetry.group.dev.dependencies.ruff": "^0.8",
    }

    pyproject["build-system"]["requires"] = []

    with pytest.raises(AssertionError):
        _collect_poetry_dependency_versions(pyproject)

    pyproject["build-system"]["requires"] = ["poetry-core==2.4.1"]
    pyproject["tool"]["poetry"]["dev-dependencies"] = {"ruff": "^0.8"}

    with pytest.raises(AssertionError):
        _collect_poetry_dependency_versions(pyproject)

    del pyproject["tool"]["poetry"]["dev-dependencies"]
    pyproject["project"]["dependencies"] = ["requests>=2"]

    with pytest.raises(AssertionError):
        _collect_poetry_dependency_versions(pyproject)

    pyproject["project"]["dependencies"] = ["requests==2.34.2"]
    pyproject["project"]["optional-dependencies"] = {"dev": ["ruff>=0.8"]}

    with pytest.raises(AssertionError):
        _collect_poetry_dependency_versions(pyproject)

    pyproject["project"]["optional-dependencies"] = {"dev": ["ruff==0.8.0"]}
    pyproject["tool"]["poetry"]["scripts"] = {"old-script": "old.module:main"}

    with pytest.raises(AssertionError):
        _collect_poetry_dependency_versions(pyproject)

    del pyproject["tool"]["poetry"]["scripts"]
    pyproject["tool"]["poetry"]["version"] = "9.9.9"

    with pytest.raises(AssertionError):
        _collect_poetry_dependency_versions(pyproject)

    del pyproject["tool"]["poetry"]["version"]
    pyproject["dependency-groups"] = {"dev": ["ruff>=0.8"]}

    with pytest.raises(AssertionError):
        _collect_poetry_dependency_versions(pyproject)


def test_poetry_dependencies_use_exact_direct_pins():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )

    dependency_versions = _collect_poetry_dependency_versions(pyproject)
    assert dependency_versions
    for name, version in dependency_versions.items():
        assert _is_exact_stable_version_pin(version), (
            f"{name} is not exactly pinned to a stable version: {version}"
        )


def test_poetry_lockfile_tracks_direct_runtime_pins():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    lock_path = REPO_ROOT / "poetry.lock"

    assert lock_path.is_file()
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    assert lock["metadata"]["lock-version"] == "2.1"
    assert (
        lock["metadata"]["python-versions"] == pyproject["project"]["requires-python"]
    )

    locked_versions = {
        package["name"]: f"=={package['version']}" for package in lock["package"]
    }
    direct_requirements = list(pyproject["project"].get("dependencies", ()))
    for requirements in pyproject["project"].get("optional-dependencies", {}).values():
        direct_requirements.extend(requirements)

    assert direct_requirements
    for requirement in direct_requirements:
        requirement_name = _requirement_name(requirement)
        assert locked_versions[requirement_name] == _requirement_version(requirement)

    assert lock["extras"] == {
        "databricks": ["databricks-sdk"],
        "test": ["blake3", "pytest"],
    }


def test_runtime_packaging_pin_stays_databricks_ml_compatible():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    dependency_versions = _collect_poetry_dependency_versions(pyproject)

    assert dependency_versions["project.dependencies.packaging"] == "==26.3"


def test_poetry_metadata_keeps_conflicting_serving_engines_out_of_core_resolver():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    dependencies = pyproject["project"].get("dependencies", ())
    optional_dependencies = pyproject["project"].get("optional-dependencies", {})
    dependency_names = {_requirement_name(requirement) for requirement in dependencies}
    optional_dependency_names_by_extra = {
        extra_name: {_requirement_name(requirement) for requirement in requirements}
        for extra_name, requirements in optional_dependencies.items()
    }
    optional_dependency_names = set().union(
        *optional_dependency_names_by_extra.values()
    )

    assert "vllm" not in dependency_names
    assert "sglang" not in dependency_names
    assert "vllm" not in optional_dependencies
    assert "sglang" not in optional_dependencies
    assert "serving" not in optional_dependencies
    assert "vllm-kv-injection" not in optional_dependency_names
    assert "sglang-kv-injection" not in optional_dependency_names


def test_public_and_adapter_packages_publish_pep561_markers():
    pyproject = tomllib.loads(
        (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    )
    includes = {
        include["path"]
        for include in pyproject["tool"]["poetry"]["include"]
        if include.get("format") == ["sdist", "wheel"]
    }
    marker_paths = (
        "src/cachet/py.typed",
        "src/document_kv_cache/py.typed",
        "src/vllm_kv_injection/py.typed",
        "src/sglang_kv_injection/py.typed",
    )

    for marker_path in marker_paths:
        assert (REPO_ROOT / marker_path).is_file()
        assert marker_path in includes
