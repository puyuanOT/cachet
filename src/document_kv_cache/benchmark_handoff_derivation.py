"""Give another method's identity to Vanilla KV handoffs, over the same payload files.

Attuner, InfoFlow KV, and CacheBlend store exactly Vanilla KV's payload bytes; only the
handoff differs: its artifact identity, cache method, and reuse plan. A job that serves
several of these methods can therefore generate the payloads once, as Vanilla KV, and
derive the other methods' handoffs, which point at the same files and their cold-load
sidecars. The derived handoff equals the one the method's own generator would write.

    python -m document_kv_cache.benchmark_handoff_derivation --cache-method infoflow_kv \
        --dataset hotpotqa --input-jsonl prepared.jsonl --source-manifest-json vanilla.json \
        --output-dir handoffs-infoflow_kv --output-manifest-json infoflow_kv.json

``CACHET_ATTUNER_CHECKPOINT*`` name Attuner's merged checkpoint and
``CACHET_TRANSFORMERS_TOKENIZER_*`` InfoFlow KV's tokenizer, as for their generators.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from importlib import import_module
from pathlib import Path
from typing import Any

from document_kv_cache.artifact_identity import AdapterIdentity, ArtifactIdentity, method_config_digest
from document_kv_cache.attuner import attuner_adapter_from_env, attuner_method_config
from document_kv_cache.benchmark_handoffs import (
    BenchmarkHandoffManifest,
    read_benchmark_handoff_manifest_json,
    write_benchmark_handoff_manifest_json,
)
from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.engine_adapters import (
    ServingBackend,
    read_engine_adapter_request_json,
    validate_engine_adapter_request_record,
)
from document_kv_cache.methods import default_method_registry
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.reuse_contract import PrefixCoverage
from document_kv_cache.selective_recompute import selection_needs_question, selective_recompute_method_config
from document_kv_cache.storage import local_path

__all__ = ["VANILLA_PAYLOAD_METHODS", "derive_benchmark_handoffs", "main"]

# Methods whose payload bytes are Vanilla KV's by contract.
VANILLA_PAYLOAD_METHODS = (
    CacheGenerationMethod.ATTUNER,
    CacheGenerationMethod.INFOFLOW_KV,
    CacheGenerationMethod.CACHEBLEND,
)


def derive_benchmark_handoffs(
    manifest: BenchmarkHandoffManifest,
    *,
    cache_method: CacheGenerationMethod | str,
    output_dir: str | Path,
    adapter_identity: AdapterIdentity | None = None,
    question_token_ids: Callable[[str, str], Sequence[int]] | None = None,
) -> tuple[BenchmarkHandoffManifest, ArtifactIdentity]:
    """Write ``cache_method``'s handoffs over a Vanilla KV manifest's payloads.

    ``adapter_identity`` is the served reader adapter, for Attuner. ``question_token_ids``
    returns an example's question tokens from its dataset and example id, for a method
    whose selector reads the question. Returns the new manifest and its artifact identity.
    """

    method = default_method_registry().get(cache_method, require_implemented=True)
    if method.method_id not in VANILLA_PAYLOAD_METHODS:
        raise ValueError(f"{method.method_id} does not store Vanilla KV's payloads")
    if method.requires_adapter_identity:
        if adapter_identity is None:
            raise ValueError(f"{method.method_id} handoffs need an adapter identity")
        config = attuner_method_config(adapter_identity)
    elif adapter_identity is not None:
        raise ValueError(f"{method.method_id} handoffs take no adapter identity")
    else:
        config = selective_recompute_method_config(method.method_id)
    plan = method.reuse_plan()
    needs_question = selection_needs_question(plan)
    if needs_question and question_token_ids is None:
        raise ValueError(f"{method.method_id} handoffs need each example's question tokens")
    entries, identities = [], {}
    for entry in manifest.entries:
        if entry.handoff_json is None:
            raise ValueError("handoffs can be derived only from handoff files")
        record = copy.deepcopy(read_engine_adapter_request_json(entry.handoff_json, expected_backend=ServingBackend.VLLM))
        source = ArtifactIdentity.from_record(record["handle"]["artifact_identity"])
        if source.method_id != CacheGenerationMethod.VANILLA_PREFILL:
            raise ValueError(f"{entry.handoff_json} is a {source.method_id} handoff, not Vanilla KV's")
        identity = replace(
            source,
            method_id=method.method_id,
            method_version=method.artifact_version,
            method_config_digest=method_config_digest(config),
            adapter=adapter_identity,
        )
        identities[identity.artifact_id] = identity
        record["handle"].update(artifact_identity=identity.to_record(), cache_method=method.method_id)
        record["reuse_plan"] = plan.to_record()
        record["metadata"].update(
            {
                "document_kv.artifact_id": identity.artifact_id,
                "document_kv.cache_method": method.method_id,
                "document_kv.method_config_digest": identity.method_config_digest,
                "document_kv.method_version": identity.method_version,
                "document_kv.reuse_capability_id": plan.capability_id,
            }
        )
        validate_engine_adapter_request_record(record)
        path = local_path(str(output_dir)) / entry.dataset / Path(entry.handoff_json).name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        entries.append(
            replace(
                entry,
                handoff_json=str(path),
                cache_method=method.method_id,
                artifact_id=identity.artifact_id,
                # As in generation: a complete prefix leaves no cached tail for the engine to compute.
                runtime_prefix_text="" if plan.prefix_coverage == PrefixCoverage.COMPLETE else entry.runtime_prefix_text,
                question_token_ids=tuple(question_token_ids(entry.dataset, entry.example_id)) if needs_question and question_token_ids else (),
            )
        )
    if len(identities) != 1:
        raise ValueError("the source manifest mixes artifact identities")
    return BenchmarkHandoffManifest(entries=tuple(entries)), next(iter(identities.values()))


def _question_tokens_from_env(input_jsonl: str, dataset: str) -> Callable[[str, str], Sequence[int]]:
    """Tokenize each example's query alone with the generator's tokenizer, as handoff generation does."""

    name = os.environ.get("CACHET_TRANSFORMERS_TOKENIZER_ID") or os.environ.get("CACHET_TRANSFORMERS_MODEL_ID")
    if not name:
        raise ValueError("set CACHET_TRANSFORMERS_TOKENIZER_ID to tokenize the questions")
    revision = os.environ.get("CACHET_TRANSFORMERS_TOKENIZER_REVISION") or None
    tokenizer = import_module("transformers").AutoTokenizer.from_pretrained(name, revision=revision)
    queries: Mapping[tuple[str, str], str] = {
        (example.dataset, example.example_id): example.query for example in load_benchmark_jsonl(input_jsonl, dataset=dataset)
    }
    return lambda name, example_id: tokenizer(queries[name, example_id], add_special_tokens=False)["input_ids"]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Derive another method's handoffs from Vanilla KV's, over the same payload files.")
    parser.add_argument("--cache-method", required=True, choices=[method.value for method in VANILLA_PAYLOAD_METHODS])
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-jsonl", required=True, help="Prepared benchmark JSONL the source handoffs were generated from.")
    parser.add_argument("--source-manifest-json", required=True, help="Vanilla KV's benchmark handoff manifest.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--output-manifest-json", required=True)
    parser.add_argument("--artifact-identity-output-json", required=True)
    args = parser.parse_args(argv)
    try:
        method = CacheGenerationMethod(args.cache_method)
        manifest, identity = derive_benchmark_handoffs(
            read_benchmark_handoff_manifest_json(args.source_manifest_json),
            cache_method=method,
            output_dir=args.output_dir,
            adapter_identity=attuner_adapter_from_env() if method == CacheGenerationMethod.ATTUNER else None,
            question_token_ids=_question_tokens_from_env(args.input_jsonl, args.dataset) if method == CacheGenerationMethod.INFOFLOW_KV else None,
        )
        write_benchmark_handoff_manifest_json(manifest, args.output_manifest_json)
        identity_path = local_path(args.artifact_identity_output_json)
        identity_path.parent.mkdir(parents=True, exist_ok=True)
        identity_path.write_text(json.dumps(identity.to_record(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        summary: dict[str, Any] = {"ok": True, "entries": len(manifest.entries), "cache_method": method.value, "artifact_id": identity.artifact_id}
        print(json.dumps(summary, sort_keys=True))
    except Exception as exc:
        print(json.dumps({"ok": False, "error": str(exc), "error_type": type(exc).__name__}, sort_keys=True))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
