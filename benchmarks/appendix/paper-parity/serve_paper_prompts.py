"""Serve one paper's prompts through Cachet's generator, handoffs, loader, and vLLM connector.

Reads the rows ``paper_inputs.py`` writes. For each example Cachet's own generator computes
the cached segments from their exact token ids, Cachet's workflow writes the artifact and
handoff, and vLLM serves every arm, one request at a time and greedily:

- ``full_prefill``: the authors' full prompt, with no handoff;
- ``vanilla_prefill``, ``infoflow_kv``, ``attuner``: Vanilla KV's payload under that
  method's handoff (``derive_benchmark_handoffs``);
- ``kv_packet``: KV Packet's own payload.

Only the source of the token ids differs from a release run. The generator normally
tokenizes each segment's text; here ``SegmentTokenizer`` returns the paper's ids for it, and
the provider still checks every artifact's token digest against the request.

Runs in the vLLM serving environment. Writes one JSON row per example and arm, with the
answer's text, which stays off the repository. ``--recompute-tokens`` changes InfoFlow KV's
token count for the gap test only; those runs are diagnostics, not the registered method.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

from document_kv_cache.benchmark_handoff_derivation import derive_benchmark_handoffs
from document_kv_cache.benchmark_handoffs import BenchmarkHandoffEntry, BenchmarkHandoffManifest
from document_kv_cache.artifact_identity import method_config_digest
from document_kv_cache.engine_adapters import build_engine_adapter_request, vllm_adapter_spec
from document_kv_cache.engine_probe import write_engine_adapter_handoff_bundle
from document_kv_cache.manifest import InMemoryManifestStore
from document_kv_cache.methods import method_spec
from document_kv_cache.model_profiles import layout_for_model
from document_kv_cache.models import DocumentKVRequest
from document_kv_cache.workflow import CacheBuildConfig, DocumentKVWorkflow, SourceDocument

FULL = "full_prefill"
VANILLA = "vanilla_prefill"
OWN_PAYLOAD_ARMS = (VANILLA, "kv_packet")
DERIVED_ARMS = ("infoflow_kv", "attuner")
PROMPT_TEMPLATE_VERSION = "paper-parity-v1"


class SegmentTokenizer:
    """Returns the token ids registered for a segment's name; everything else is the real tokenizer."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer, self._segments = tokenizer, threading.local()

    def register(self, segments: Mapping[str, Sequence[int]]) -> None:
        self._segments.value = {name: list(ids) for name, ids in segments.items()}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._tokenizer, name)

    def __call__(self, text: Any, **options: Any) -> Any:
        segments = getattr(self._segments, "value", {})
        if not isinstance(text, str) or text not in segments:
            return self._tokenizer(text, **options)
        import torch

        ids = torch.tensor([segments[text]], dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


class HandoffBuilder:
    """Writes one example's payload and its arms' handoffs with Cachet's own workflow."""

    def __init__(self, generator: Any, *, arms: Sequence[str], dtype: str, model_id: str, adapter: Any = None) -> None:
        own = [arm for arm in arms if arm in OWN_PAYLOAD_ARMS]
        self.derived = [arm for arm in arms if arm in DERIVED_ARMS]
        self.source = "kv_packet" if own == ["kv_packet"] else VANILLA
        if "kv_packet" in arms and (self.derived or VANILLA in arms):
            raise ValueError("KV Packet's payloads are its own; run it without Vanilla KV's arms")
        self.arms, self.generator, self.adapter = tuple(arms), generator, adapter
        base = getattr(generator, "_base", generator)
        self.tokenizer = base.tokenizer = SegmentTokenizer(base.tokenizer)
        self.layout = layout_for_model(
            model_id, dtype=dtype, pre_rope=True, rope_theta=generator.rope_theta, rope_rotary_dim=generator.rope_rotary_dim,
            key_position_encoding="pre_rope", storage_layout="separate_key_value", shares_kv_storage=False,
        )
        generator.bind_layout(self.layout)
        method = method_spec(self.source)
        self.config = CacheBuildConfig(
            model_id=self.layout.model_id, lora_id=self.layout.lora_id, prompt_template_version=PROMPT_TEMPLATE_VERSION, dtype=self.layout.dtype,
            layout_version=self.layout.layout_version, cache_method=self.source, storage_layout=self.layout.storage_layout,
            payload_axis_order=self.layout.payload_axis_order, method_version=method.artifact_version,
            method_config_digest=method_config_digest(getattr(generator, "method_config", {})), model_revision=generator.model_revision,
            tokenizer_id=generator.tokenizer_id, tokenizer_revision=generator.tokenizer_revision, generator_version=generator.generator_version,
            artifact_format_id=method.artifact_format.format_id, artifact_format_version=method.artifact_format.version, runtime_kv_dtype=self.layout.dtype,
            adapter_identity=getattr(generator, "adapter_identity", None) if method.requires_adapter_identity else None,
        )
        self._gpu = threading.Lock()

    def build(self, row: Mapping[str, Any], directory: Path) -> dict[str, dict[str, Any]]:
        """The transfer parameters of each cached arm. ``directory`` holds the files until the example is served."""

        names = {f"segment-{index}": ids for index, ids in enumerate(row["segments"])}
        self.tokenizer.register(names)
        directory.mkdir(parents=True)
        document = f"{row['dataset']}-{row['id']}"
        workflow = DocumentKVWorkflow.with_storage(manifest=InMemoryManifestStore())
        generated = workflow.generate_cache(
            documents=[SourceDocument.from_texts(document_id=document, chunks={name: name for name in names})],
            generator=_Locked(self.generator, self._gpu), config=self.config, shard_uri=str(directory / "shard.kvpack"),
        )
        request = DocumentKVRequest(
            request_id=document, task_id="paper-parity", model_id=self.layout.model_id, lora_id=self.layout.lora_id,
            prompt_template_version=PROMPT_TEMPLATE_VERSION, document_chunks={document: list(names)}, include_static=False,
        )
        ready = workflow.prepare_for_engine(request, layout=self.layout, cache_method=generated.cache_method, training_artifacts=generated.training_artifacts)
        handoff, payload = directory / "handoff.json", directory / "payload.kv"
        spec = vllm_adapter_spec()
        write_engine_adapter_handoff_bundle(
            build_engine_adapter_request(ready, spec=spec), handoff, payload_uri=str(payload), require_external_payload_uri=True, adapter_spec=spec,
        )
        (directory / "shard.kvpack").unlink()
        entry = BenchmarkHandoffEntry(
            dataset=row["dataset"], example_id=row["id"], request_id=document, handoff_json=str(handoff), payload_uri=str(payload),
            cache_method=self.source, artifact_id=ready.handle.artifact_identity.artifact_id,
        )
        params = {self.source: entry.kv_transfer_params()}
        for arm in self.derived:
            derived, _ = derive_benchmark_handoffs(
                BenchmarkHandoffManifest(entries=(entry,)), cache_method=arm, output_dir=directory / arm,
                adapter_identity=self.adapter if arm == "attuner" else None, question_token_ids=lambda _dataset, _example: row["question"],
            )
            params[arm] = derived.entries[0].kv_transfer_params()
        return {arm: params[arm] for arm in self.arms if arm != FULL}


class _Locked:
    """A generator whose forward pass runs alone, while hashing and writing run beside others'."""

    def __init__(self, generator: Any, lock: threading.Lock) -> None:
        self._generator, self._lock = generator, lock

    def __getattr__(self, name: str) -> Any:
        return getattr(self._generator, name)

    def generate(self, **options: Any) -> Any:
        with self._lock:
            return self._generator.generate(**options)


def prompt_token_ids(row: Mapping[str, Any], arm: str) -> list[int]:
    return list(row["full"]) if arm == FULL else [token for segment in row["segments"] for token in segment] + list(row["rest"])


def prefetched(builder: HandoffBuilder | None, rows: Sequence[Mapping[str, Any]], work: Path, *, workers: int, ahead: int) -> Iterator[tuple[Mapping[str, Any], dict[str, Any], Path]]:
    """Each row with its handoffs, in order, building up to ``ahead`` examples early."""

    if builder is None:
        for row in rows:
            yield row, {}, work / "none"
        return
    with ThreadPoolExecutor(workers) as pool:
        pending: list[tuple[Mapping[str, Any], Future[dict[str, Any]], Path]] = []
        upcoming = iter(enumerate(rows))
        while True:
            while len(pending) < ahead and (item := next(upcoming, None)) is not None:
                directory = work / f"example-{item[0]}"
                pending.append((item[1], pool.submit(builder.build, item[1], directory), directory))
            if not pending:
                return
            row, future, directory = pending.pop(0)
            yield row, future.result(), directory
            shutil.rmtree(directory, ignore_errors=True)


def build_generator(method: str) -> Any:
    if method == "kv_packet":
        from document_kv_cache.kv_packet import build_kv_packet_chunk_generator

        return build_kv_packet_chunk_generator()
    from document_kv_cache.transformers_generator import build_pre_rope_transformers_kv_chunk_generator

    return build_pre_rope_transformers_kv_chunk_generator()


def force_recompute_tokens(count: int) -> None:
    """Gap test only: InfoFlow KV recomputes ``count`` eligible tokens whatever the context's length."""

    from vllm_kv_injection import selective_recompute

    selective_recompute.selection_count = lambda _context, _ratio, *, eligible_tokens: min(count, eligible_tokens)  # type: ignore[assignment]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--arms", required=True, help=f"comma-separated, from {(FULL, *OWN_PAYLOAD_ARMS, *DERIVED_ARMS)}")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--telemetry-jsonl", required=True, type=Path)
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--served-model", required=True, help="what vLLM serves: the base model, or Attuner's merged checkpoint")
    parser.add_argument("--served-revision")
    parser.add_argument("--layout-model-id", default="qwen3:4b-instruct")
    parser.add_argument("--max-model-len", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--ahead", type=int, default=8)
    parser.add_argument("--recompute-tokens", type=int)
    args = parser.parse_args(argv)
    arms = tuple(args.arms.split(","))
    if len(set(arms)) != len(arms) or not set(arms) <= {FULL, *OWN_PAYLOAD_ARMS, *DERIVED_ARMS}:
        parser.error("unknown or repeated arm")
    rows = [json.loads(line) for line in args.input_jsonl.read_text(encoding="utf-8").splitlines()][args.start : args.end]

    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm_kv_injection.vllm_transfer_config import document_kv_transfer_config

    if args.recompute_tokens is not None:
        force_recompute_tokens(args.recompute_tokens)
    llm = LLM(
        model=args.served_model, revision=args.served_revision, tokenizer_revision=args.served_revision, dtype="bfloat16", max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len, max_num_seqs=1, block_size=16, enforce_eager=True, gpu_memory_utilization=args.gpu_memory_utilization,
        kv_transfer_config=KVTransferConfig(**document_kv_transfer_config(telemetry_jsonl=str(args.telemetry_jsonl))),
    )
    cached = [arm for arm in arms if arm != FULL]
    builder = None
    if cached:
        adapter = None
        if "attuner" in arms:
            from document_kv_cache.attuner import read_reader_adapter_sidecar

            adapter = read_reader_adapter_sidecar(args.served_model)
        builder = HandoffBuilder(build_generator(cached[0]), arms=arms, dtype="bfloat16", model_id=args.layout_model_id, adapter=adapter)
    with args.output.open("w", encoding="utf-8") as handle:
        for row, transfers, _directory in prefetched(builder, rows, args.work_dir, workers=args.workers, ahead=args.ahead):
            for arm in arms:
                transfer = transfers.get(arm)
                sampling = SamplingParams(temperature=0, max_tokens=row["max_tokens"], extra_args=None if transfer is None else {"kv_transfer_params": transfer})
                request = {"prompt_token_ids": prompt_token_ids(row, arm), "cache_salt": f"{row['dataset']}-{row['id']}-{arm}"}
                answer = llm.generate([request], sampling, use_tqdm=False)[0].outputs[0]
                handle.write(json.dumps({
                    "dataset": row["dataset"], "id": row["id"], "arm": arm, "text": answer.text, "output_tokens": len(answer.token_ids),
                    "finish_reason": answer.finish_reason, "prompt_tokens": len(request["prompt_token_ids"]),
                }, ensure_ascii=False) + "\n")
                handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
