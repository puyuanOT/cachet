"""Attuner: serve a checkpoint that reads Vanilla KV through a merged query-projection LoRA.

Attuner (arXiv 2609.36722) trains a LoRA on the query projections so a model can
read KV computed for each document alone by the unmodified base model. Keys and
values never pass through the adapter, so the artifacts are Vanilla KV's: the
base model's pre-RoPE per-document KV, re-roped at injection to the positions the
adapter was trained on. Serving merges the adapter into the weights.

This module

- merges a trained adapter into a base checkpoint and writes a sidecar,
  ``cachet-reader-adapter.json``, naming the adapter and the merged files;
- verifies a merged checkpoint against its sidecar; and
- generates Attuner artifacts: Vanilla KV from the base model, under an
  ``ArtifactIdentity`` whose ``reader_lora`` adapter names the merged checkpoint.

The vLLM provider reads the sidecar from the directory vLLM serves and injects
only artifacts that name the same adapter; see ``docs/attuner.md``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from document_kv_cache.artifact_identity import (
    ADAPTER_KIND_READER_LORA,
    DOCUMENT_POSITIONS_SEGMENT_START,
    AdapterIdentity,
    canonical_json_sha256,
    method_config_digest,
)
from document_kv_cache.kvpack import PackChunk
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.reuse_contract import PositionHandling
from document_kv_cache.transformers_generator import (
    TransformersKVChunkGenerator,
    _build_transformers_kv_chunk_generator,
)
from document_kv_cache.workflow import CacheBuildConfig, SourceChunk, SourceDocument, TrainingArtifacts

__all__ = [
    "ATTUNER_ADAPTER_CONFIG_FILE",
    "ATTUNER_ADAPTER_WEIGHTS_FILE",
    "ATTUNER_TARGET_MODULE",
    "CACHET_ATTUNER_CHECKPOINT_ENV",
    "CACHET_ATTUNER_CHECKPOINT_SHA256_ENV",
    "READER_ADAPTER_CHECKPOINT_RECORD_TYPE",
    "READER_ADAPTER_SIDECAR",
    "AttunerChunkGenerator",
    "attuner_adapter_from_env",
    "attuner_method_config",
    "build_attuner_chunk_generator",
    "checkpoint_file_digests",
    "fold_q_lora",
    "main",
    "merge_attuner_adapter",
    "read_reader_adapter_sidecar",
    "verify_reader_adapter_checkpoint",
]

READER_ADAPTER_SIDECAR = "cachet-reader-adapter.json"
READER_ADAPTER_CHECKPOINT_RECORD_TYPE = "document_kv.reader_adapter_checkpoint.v1"
ATTUNER_ADAPTER_WEIGHTS_FILE = "adapter.pt"
ATTUNER_ADAPTER_CONFIG_FILE = "adapter_config.json"
ATTUNER_TARGET_MODULE = "q_proj"
CACHET_ATTUNER_CHECKPOINT_ENV = "CACHET_ATTUNER_CHECKPOINT"
CACHET_ATTUNER_CHECKPOINT_SHA256_ENV = "CACHET_ATTUNER_CHECKPOINT_SHA256"
_Q_PROJ_WEIGHT = "model.layers.{layer}.self_attn.q_proj.weight"


def attuner_method_config(adapter: AdapterIdentity) -> dict[str, Any]:
    """Method configuration whose digest binds Attuner artifacts to one merged checkpoint."""

    _require_reader_adapter(adapter)
    return {"method": CacheGenerationMethod.ATTUNER.value, "adapter": adapter.to_record()}


def checkpoint_file_digests(directory: str | Path) -> dict[str, str]:
    """SHA-256 of every file a server loads from a checkpoint directory.

    Covers the top-level regular files except hidden ones and the sidecar.
    Subdirectories are rejected, since an engine could read files in them that
    no digest covers.
    """

    root = Path(directory)
    digests: dict[str, str] = {}
    for path in sorted(root.iterdir()):
        if path.name.startswith(".") or path.name == READER_ADAPTER_SIDECAR:
            continue
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"checkpoint entry {path.name!r} is not a regular file")
        digests[path.name] = _sha256_file(path)
    if not digests:
        raise ValueError(f"{root} holds no checkpoint files")
    return digests


def read_reader_adapter_sidecar(directory: str | Path) -> AdapterIdentity | None:
    """Return the reader adapter a checkpoint directory's sidecar names, or None without one."""

    path = Path(directory) / READER_ADAPTER_SIDECAR
    if not path.is_file():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    adapter, _files = _parse_sidecar(record)
    return adapter


def verify_reader_adapter_checkpoint(directory: str | Path, *, expected_sha256: str | None = None) -> AdapterIdentity:
    """Check every file of a merged checkpoint against its sidecar and return its adapter."""

    path = Path(directory) / READER_ADAPTER_SIDECAR
    if not path.is_file():
        raise ValueError(f"{directory} has no {READER_ADAPTER_SIDECAR}")
    adapter, files = _parse_sidecar(json.loads(path.read_text(encoding="utf-8")))
    actual = checkpoint_file_digests(directory)
    if actual != files:
        changed = sorted(set(actual) ^ set(files) | {name for name in actual if files.get(name) != actual[name]})
        raise ValueError(f"checkpoint files differ from {READER_ADAPTER_SIDECAR}: {changed}")
    if expected_sha256 is not None and adapter.merged_checkpoint_sha256 != expected_sha256:
        raise ValueError(
            f"merged checkpoint digest is {adapter.merged_checkpoint_sha256}, expected {expected_sha256}"
        )
    return adapter


def fold_q_lora(
    weights: Mapping[str, Any],
    adapter_state: Mapping[str, Any],
    *,
    rank: int,
    alpha: float,
    layers: Sequence[int],
) -> dict[str, Any]:
    """Return each adapted layer's query weight with ``alpha / rank * B @ A`` added.

    ``weights`` maps checkpoint tensor names to tensors and may hold any subset of
    the model; only the adapted query projections it holds are returned. The sum
    is computed in float32 and stored in the weight's own dtype.
    """

    scale = float(alpha) / int(rank)
    merged: dict[str, Any] = {}
    for layer in layers:
        name = _Q_PROJ_WEIGHT.format(layer=layer)
        if name not in weights:
            continue
        weight = weights[name]
        lora_a = adapter_state[f"{layer}.{ATTUNER_TARGET_MODULE}.lora_a"].float()
        lora_b = adapter_state[f"{layer}.{ATTUNER_TARGET_MODULE}.lora_b"].float()
        if lora_a.shape[0] != rank or lora_b.shape[1] != rank:
            raise ValueError(f"layer {layer} adapter does not have rank {rank}")
        if tuple(lora_b.shape[:1]) + tuple(lora_a.shape[1:]) != tuple(weight.shape):
            raise ValueError(f"layer {layer} adapter does not match {name} of shape {tuple(weight.shape)}")
        merged[name] = (weight.float() + scale * (lora_b @ lora_a)).to(weight.dtype)
    return merged


def merge_attuner_adapter(
    base_dir: str | Path,
    adapter_dir: str | Path,
    output_dir: str | Path,
    *,
    base_model_id: str,
    base_model_revision: str,
    source: str,
    document_positions: str | None = None,
) -> AdapterIdentity:
    """Merge a trained Attuner adapter into a base checkpoint and write its sidecar.

    ``adapter_dir`` holds ``adapter.pt`` (``"<layer>.q_proj.lora_a"`` and
    ``"<layer>.q_proj.lora_b"`` tensors) and ``adapter_config.json`` (``rank``,
    ``alpha``, ``layers`` as an inclusive ``[first, last]`` range, and ``target``),
    as the Attuner training harness writes them; the authors' trainer writes the range
    as ``layer_start`` and ``layer_end``. ``document_positions`` is ``"segment_start"``
    for an adapter trained on documents at local positions, the paper's method. Every
    other base file is copied unchanged. Requires torch and safetensors.
    """

    import torch
    from safetensors.torch import load_file, save_file

    base, adapter_path, output = Path(base_dir), Path(adapter_dir), Path(output_dir)
    if output.exists():
        raise FileExistsError(f"{output} already exists")
    config = json.loads((adapter_path / ATTUNER_ADAPTER_CONFIG_FILE).read_text(encoding="utf-8"))
    if config.get("target") != ATTUNER_TARGET_MODULE:
        raise ValueError(f"Attuner adapters target {ATTUNER_TARGET_MODULE}, not {config.get('target')!r}")
    first, last = config["layers"] if "layers" in config else (config["layer_start"], config["layer_end"])
    layers = tuple(range(int(first), int(last) + 1))
    rank, alpha = int(config["rank"]), float(config["alpha"])
    weights_file = adapter_path / ATTUNER_ADAPTER_WEIGHTS_FILE
    adapter_state = torch.load(weights_file, map_location="cpu", weights_only=True)
    expected_keys = {f"{layer}.{ATTUNER_TARGET_MODULE}.{part}" for layer in layers for part in ("lora_a", "lora_b")}
    if set(adapter_state) != expected_keys:
        raise ValueError("adapter tensors do not match the layers adapter_config.json names")
    base_files = checkpoint_file_digests(base)
    shards = sorted(name for name in base_files if name.endswith(".safetensors"))
    if not shards:
        raise ValueError(f"{base} holds no safetensors weights")
    staging = output.with_name(output.name + ".partial")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    merged_names: list[str] = []
    for name in base_files:
        if name not in shards:
            shutil.copyfile(base / name, staging / name)
            continue
        tensors = load_file(base / name)
        merged = fold_q_lora(tensors, adapter_state, rank=rank, alpha=alpha, layers=layers)
        merged_names.extend(merged)
        tensors.update(merged)
        save_file(tensors, staging / name, metadata={"format": "pt"})
    if sorted(merged_names) != sorted(_Q_PROJ_WEIGHT.format(layer=layer) for layer in layers):
        raise ValueError("the base checkpoint does not hold each adapted query projection exactly once")
    files = checkpoint_file_digests(staging)
    adapter = AdapterIdentity(
        kind=ADAPTER_KIND_READER_LORA,
        adapter_sha256=_sha256_file(weights_file),
        source=source,
        train_config_sha256=method_config_digest(config),
        rank=rank,
        alpha=alpha,
        target_modules=(ATTUNER_TARGET_MODULE,),
        layers=layers,
        base_model_id=base_model_id,
        base_model_revision=base_model_revision,
        merged_checkpoint_sha256=_files_digest(files),
        document_positions=document_positions,
    )
    record = {"record_type": READER_ADAPTER_CHECKPOINT_RECORD_TYPE, "adapter": adapter.to_record(), "files": files}
    (staging / READER_ADAPTER_SIDECAR).write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    staging.rename(output)
    return adapter


class AttunerChunkGenerator:
    """Generate Attuner artifacts: Vanilla KV from the base model, named for one merged checkpoint.

    Generation delegates to the pre-RoPE Transformers generator, which must load
    the adapter's base model at its revision. The bytes match Vanilla KV's; the
    identity differs, because its method configuration names the adapter.
    """

    pre_rope = True
    position_handling = PositionHandling.REROPE_AT_INJECTION

    def __init__(self, base: TransformersKVChunkGenerator, adapter: AdapterIdentity) -> None:
        if not isinstance(base, TransformersKVChunkGenerator):
            raise TypeError("base must be a TransformersKVChunkGenerator")
        if not base.pre_rope:
            raise ValueError("Attuner requires a pre-RoPE Transformers generator")
        _require_reader_adapter(adapter)
        if (base.model_id, base.model_revision) != (adapter.base_model_id, adapter.base_model_revision):
            raise ValueError(
                f"the generator loads {base.model_id}@{base.model_revision}, but the adapter was trained "
                f"on {adapter.base_model_id}@{adapter.base_model_revision}"
            )
        self._base = base
        self.adapter_identity = adapter
        self.method_config = attuner_method_config(adapter)

    def __getattr__(self, name: str) -> Any:
        # Identity and tokenizer attributes (model_id, tokenizer, rope_theta,
        # layout, ...) are the base generator's.
        if name.startswith("__") or name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)

    def bind_layout(self, layout: Any) -> None:
        self._base.bind_layout(layout)

    def generate(
        self,
        *,
        document: SourceDocument,
        chunk: SourceChunk,
        config: CacheBuildConfig,
        training_artifacts: TrainingArtifacts | None = None,
    ) -> PackChunk:
        if config.cache_method != CacheGenerationMethod.ATTUNER:
            raise ValueError("AttunerChunkGenerator builds attuner artifacts only")
        if config.adapter_identity != self.adapter_identity:
            raise ValueError("CacheBuildConfig.adapter_identity must be the generator's adapter")
        return self._base.generate(document=document, chunk=chunk, config=config, training_artifacts=training_artifacts)


def build_attuner_chunk_generator() -> AttunerChunkGenerator:
    """Build the registered Attuner generator from Cachet environment variables.

    The base model comes from the ``CACHET_TRANSFORMERS_*`` variables, as for the
    Vanilla generator. ``CACHET_ATTUNER_CHECKPOINT`` names the merged checkpoint
    directory whose sidecar names the adapter, and
    ``CACHET_ATTUNER_CHECKPOINT_SHA256`` its expected merged-checkpoint digest.
    """

    return AttunerChunkGenerator(_build_transformers_kv_chunk_generator(pre_rope=True), attuner_adapter_from_env())


def attuner_adapter_from_env() -> AdapterIdentity:
    """The adapter of the merged checkpoint that the ``CACHET_ATTUNER_CHECKPOINT*`` variables name."""

    checkpoint = _required_env(CACHET_ATTUNER_CHECKPOINT_ENV)
    expected = _required_env(CACHET_ATTUNER_CHECKPOINT_SHA256_ENV)
    adapter = read_reader_adapter_sidecar(checkpoint)
    if adapter is None:
        raise ValueError(f"{checkpoint} has no {READER_ADAPTER_SIDECAR}")
    if adapter.merged_checkpoint_sha256 != expected:
        raise ValueError(f"{checkpoint} is merged checkpoint {adapter.merged_checkpoint_sha256}, expected {expected}")
    return adapter


def main(argv: Sequence[str] | None = None) -> int:
    """Merge an Attuner adapter into a base checkpoint, or verify a merged checkpoint."""

    parser = argparse.ArgumentParser(prog="python -m cachet.attuner", description=main.__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    merge = commands.add_parser("merge", help="merge an Attuner adapter into a base checkpoint")
    merge.add_argument("--base-dir", required=True, type=Path)
    merge.add_argument("--adapter-dir", required=True, type=Path)
    merge.add_argument("--output-dir", required=True, type=Path)
    merge.add_argument("--base-model-id", required=True)
    merge.add_argument("--base-model-revision", required=True)
    merge.add_argument("--source", required=True, help="where the adapter came from, recorded in its identity")
    merge.add_argument(
        "--document-positions",
        choices=(DOCUMENT_POSITIONS_SEGMENT_START,),
        help="for an adapter trained on documents that each start at position 0; omit for true positions",
    )
    verify = commands.add_parser("verify", help="check a merged checkpoint against its sidecar")
    verify.add_argument("--checkpoint-dir", required=True, type=Path)
    verify.add_argument("--expected-sha256")
    args = parser.parse_args(argv)
    if args.command == "merge":
        adapter = merge_attuner_adapter(
            args.base_dir,
            args.adapter_dir,
            args.output_dir,
            base_model_id=args.base_model_id,
            base_model_revision=args.base_model_revision,
            source=args.source,
            document_positions=args.document_positions,
        )
    else:
        adapter = verify_reader_adapter_checkpoint(args.checkpoint_dir, expected_sha256=args.expected_sha256)
    print(json.dumps(adapter.to_record(), indent=2, sort_keys=True))
    return 0


def _parse_sidecar(record: object) -> tuple[AdapterIdentity, dict[str, str]]:
    if not isinstance(record, Mapping) or set(record) != {"record_type", "adapter", "files"}:
        raise ValueError(f"{READER_ADAPTER_SIDECAR} must hold exactly record_type, adapter, and files")
    if record["record_type"] != READER_ADAPTER_CHECKPOINT_RECORD_TYPE:
        raise ValueError(f"{READER_ADAPTER_SIDECAR} record_type must be {READER_ADAPTER_CHECKPOINT_RECORD_TYPE!r}")
    adapter = AdapterIdentity.from_record(record["adapter"])
    _require_reader_adapter(adapter)
    files = record["files"]
    if not isinstance(files, Mapping) or not files or not all(
        isinstance(name, str) and isinstance(digest, str) for name, digest in files.items()
    ):
        raise ValueError(f"{READER_ADAPTER_SIDECAR} files must map file names to digests")
    files = dict(files)
    if _files_digest(files) != adapter.merged_checkpoint_sha256:
        raise ValueError(f"{READER_ADAPTER_SIDECAR} files do not hash to the adapter's merged_checkpoint_sha256")
    return adapter, files


def _files_digest(files: Mapping[str, str]) -> str:
    return canonical_json_sha256({"files": dict(sorted(files.items()))})


def _require_reader_adapter(adapter: object) -> None:
    if not isinstance(adapter, AdapterIdentity) or adapter.kind != ADAPTER_KIND_READER_LORA:
        raise ValueError("Attuner needs a reader_lora AdapterIdentity")


def _required_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ValueError(f"{name} must be set to build the Attuner generator")
    return value


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
