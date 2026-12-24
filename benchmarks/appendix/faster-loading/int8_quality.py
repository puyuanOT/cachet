"""Serve development examples from bf16 and from one-byte payloads, and score both.

    int8_quality.py --dataset hotpotqa --input-jsonl hotpotqa.jsonl --methods vanilla_prefill,infoflow_kv \
        --scale-table table.f32 --served-model MODEL [--served-revision REV] --work-dir DIR --output rows.jsonl --telemetry-jsonl load.jsonl

One process holds Cachet's payload generator and vLLM. For each batch of examples it writes
each dtype's handoffs with Cachet's own bundle function, while it serves the batch before,
one request at a time and greedily, with every method from both dtypes. It then deletes the
payloads. The two dtypes of an example differ
only in how its KV was stored, so their scores are compared in pairs. Attuner runs on its own
merged checkpoint, and KV Packet on its own payloads; the other methods share Vanilla KV's.

Each row holds the example's id, method, dtype, primary score, output length, and the SHA-256
of the answer; no text. Runs in the vLLM serving environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_kv_cache.benchmark_handoff_derivation import derive_benchmark_handoffs
from document_kv_cache.benchmark_handoffs import BenchmarkHandoffManifest, generate_benchmark_handoff_bundles
from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM, DatasetScoreContext, benchmark_served_prompt
from document_kv_cache.kv_scale_table import KV_SCALE_TABLE_ENV, scaled_layout_version
from document_kv_cache.model_profiles import layout_for_model
from document_kv_cache.quality_v2 import QUALITY_V2_MAX_TOKENS, quality_v2_primary_metric, quality_v2_scorer_registry

PROFILE = "qwen3:4b-instruct"
VANILLA, KV_PACKET = "vanilla_prefill", "kv_packet"
DTYPES = ("bfloat16", "int8_scaled")


def layouts(table: Path) -> dict[str, Any]:
    plain = layout_for_model(PROFILE, dtype="bfloat16")
    return {"bfloat16": plain, "int8_scaled": layout_for_model(PROFILE, dtype="int8_scaled", layout_version=scaled_layout_version(plain.layout_version, table))}


def write_handoffs(generator: Any, examples_jsonl: Path, dataset: str, methods: Sequence[str], layout: Any, directory: Path, *, adapter: Any = None) -> dict[str, BenchmarkHandoffManifest]:
    """Every method's handoffs for these examples in one dtype."""

    source = KV_PACKET if methods == [KV_PACKET] else VANILLA
    if KV_PACKET in methods and source != KV_PACKET:
        raise ValueError("KV Packet stores its own payloads; run it alone")
    # The generator serves both dtypes in turn; it binds one layout at a time.
    getattr(generator, "_base", generator).layout = None
    result = generate_benchmark_handoff_bundles(
        examples_jsonl, output_dir=directory / source, generator=generator, layout=layout, dataset=dataset, cache_method=source, segment_per_document=True, payload_chunk_checksums=True,
        model_revision=generator.model_revision, tokenizer_id=generator.tokenizer_id, tokenizer_revision=generator.tokenizer_revision, generator_version=generator.generator_version,
    )
    # The shard repeats the payloads' bytes and is not read again.
    Path(result.shard_uri).unlink()
    questions = {example.example_id: example.query for example in load_benchmark_jsonl(examples_jsonl, dataset=dataset)}
    manifests = {source: result.manifest}
    for method in methods:
        if method not in manifests:
            manifests[method], _ = derive_benchmark_handoffs(
                result.manifest, cache_method=method, output_dir=directory / method, adapter_identity=adapter if method == "attuner" else None,
                question_token_ids=(lambda _dataset, example_id: generator.tokenizer(questions[example_id], add_special_tokens=False)["input_ids"]) if method == "infoflow_kv" else None,
            )
    return {method: manifests[method] for method in methods}


def score(example: Any, text: str) -> float:
    context = DatasetScoreContext(dataset=example.dataset, example_id=example.example_id, output_text=text, references=example.references, metadata=example.metadata)
    return float(quality_v2_scorer_registry().get(example.dataset).score_output(context)[1][quality_v2_primary_metric(example.dataset)])


@dataclass(frozen=True)
class Batch:
    directory: Path
    examples: Sequence[Any]
    prompts: Mapping[str, list[int]]
    transfers: Mapping[tuple[str, str, str], Mapping[str, Any]]


def prepared(generator: Any, lines: Sequence[str], *, dataset: str, methods: Sequence[str], table: Path, work: Path, batch: int, adapter: Any = None) -> Iterator[Batch]:
    """Each batch's prompts and its handoffs in both dtypes."""

    wrap = generator.wrap_text if methods == [KV_PACKET] else None
    for start in range(0, len(lines), batch):
        directory = work / f"batch-{start}"
        directory.mkdir(parents=True)
        examples_jsonl = directory / "examples.jsonl"
        examples_jsonl.write_text("".join(f"{line}\n" for line in lines[start : start + batch]), encoding="utf-8")
        examples = load_benchmark_jsonl(examples_jsonl, dataset=dataset)
        prompts = {example.example_id: list(generator.tokenizer(benchmark_served_prompt(example, wrap_document=wrap), add_special_tokens=False)["input_ids"]) for example in examples}
        transfers: dict[tuple[str, str, str], Mapping[str, Any]] = {}
        for dtype, layout in layouts(table).items():
            for method, manifest in write_handoffs(generator, examples_jsonl, dataset, methods, layout, directory / dtype, adapter=adapter).items():
                # The request carries the whole prompt, which is what Cachet's vLLM provider requires.
                transfers |= {(dtype, method, entry.example_id): {**entry.kv_transfer_params(), DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM: "logical"} for entry in manifest.entries}
        yield Batch(directory, examples, prompts, transfers)


def one_ahead(items: Iterator[Batch]) -> Iterator[Batch]:
    """The batches in order, the next one prepared on one other thread, which alone uses the generator and its tokenizer."""

    with ThreadPoolExecutor(1) as pool:
        upcoming = pool.submit(next, items, None)
        while (item := upcoming.result()) is not None:
            upcoming = pool.submit(next, items, None)
            yield item


def serve(llm: Any, batches: Iterator[Batch], *, methods: Sequence[str], sampling: Any, ahead: bool = True) -> Iterator[dict[str, Any]]:
    """One row per example, method, and dtype; the dtype served first alternates between examples."""

    served = 0
    for batch in one_ahead(batches) if ahead else batches:
        for example in batch.examples:
            for method in methods:
                for dtype in DTYPES if served % 2 == 0 else DTYPES[::-1]:
                    request = {"prompt_token_ids": batch.prompts[example.example_id], "cache_salt": f"{example.example_id}-{method}-{dtype}"}
                    answer = llm.generate([request], sampling(batch.transfers[dtype, method, example.example_id]), use_tqdm=False)[0].outputs[0]
                    yield {
                        "example_id": example.example_id, "method": method, "dtype": dtype, "score": score(example, answer.text),
                        "output_tokens": len(answer.token_ids), "answer_sha256": hashlib.sha256(answer.text.encode("utf-8")).hexdigest(),
                    }
            served += 1
        shutil.rmtree(batch.directory)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int)
    parser.add_argument("--methods", required=True, help="comma-separated; attuner and kv_packet each alone")
    parser.add_argument("--scale-table", required=True, type=Path)
    parser.add_argument("--served-model", required=True, help="the base model, or Attuner's merged checkpoint")
    parser.add_argument("--served-revision")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--telemetry-jsonl", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=33024)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--no-prepare-ahead", action="store_true", help="prepare a batch only after the one before is served, so the two never share the GPU")
    parser.add_argument("--longest-first", type=int, default=0, help="serve only this many of the longest prompts, to check that they fit")
    args = parser.parse_args(argv)
    methods = args.methods.split(",")
    os.environ[KV_SCALE_TABLE_ENV] = str(args.scale_table)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["DOCUMENT_KV_COLD_LOAD_STRATEGY"] = "serial"
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm_kv_injection.vllm_transfer_config import document_kv_transfer_config

    from document_kv_cache.attuner import read_reader_adapter_sidecar

    if methods == [KV_PACKET]:
        from document_kv_cache.kv_packet import build_kv_packet_chunk_generator as build
    else:
        from document_kv_cache.transformers_generator import build_pre_rope_transformers_kv_chunk_generator as build
    llm = LLM(
        model=args.served_model, revision=args.served_revision, tokenizer_revision=args.served_revision, dtype="bfloat16", max_model_len=args.max_model_len, max_num_batched_tokens=args.max_model_len,
        max_num_seqs=1, block_size=16, enforce_eager=True, gpu_memory_utilization=args.gpu_memory_utilization,
        kv_transfer_config=KVTransferConfig(**document_kv_transfer_config(telemetry_jsonl=str(args.telemetry_jsonl))),
    )
    lines = [line for line in args.input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()][args.start : args.end]
    if args.longest_first:
        lines = sorted(lines, key=len, reverse=True)[: args.longest_first]
    with args.output.open("w", encoding="utf-8") as handle:
        batches = prepared(
            build(), lines, dataset=args.dataset, methods=methods, table=args.scale_table, work=args.work_dir, batch=args.batch,
            adapter=read_reader_adapter_sidecar(args.served_model) if methods == ["attuner"] else None,
        )
        for row in serve(llm, batches, methods=methods, ahead=not args.no_prepare_ahead, sampling=lambda transfer: SamplingParams(temperature=0, max_tokens=QUALITY_V2_MAX_TOKENS, extra_args={"kv_transfer_params": transfer})):
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
