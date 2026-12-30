"""Serve development examples through Cachet with full prefill and one or more cache methods, and score them.

    development_quality.py --dataset hotpotqa --input-jsonl hotpotqa.jsonl --arms full_prefill,vanilla_prefill,infoflow_kv \
        --served-model MODEL [--served-revision REV] --work-dir DIR --output rows.jsonl --telemetry-jsonl telemetry.jsonl

One process holds Cachet's payload generator and vLLM. For each batch of examples it writes the
handoffs with Cachet's own bundle function, serves the batch before one request at a time and
greedily, and deletes the payloads. Every method that stores Vanilla KV's payloads reads the same
files, so InfoFlow KV's ratios differ only in how many tokens they recompute. Attuner runs on its
own merged checkpoint and KV Packet on its own payloads, each in a run of its own.

Each row holds the example's id, arm, primary score, F1, output length, and the SHA-256 of the
answer; no text. The run fails unless every cache request loaded its payload, and every InfoFlow KV
request recomputed its tokens, exactly once. Runs in the vLLM serving environment.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from document_kv_cache.benchmark_handoff_derivation import VANILLA_PAYLOAD_METHODS, derive_benchmark_handoffs
from document_kv_cache.benchmark_handoffs import BenchmarkHandoffManifest, generate_benchmark_handoff_bundles
from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM, DatasetScoreContext, benchmark_served_prompt
from document_kv_cache.model_profiles import layout_for_model
from document_kv_cache.quality_v2 import QUALITY_V2_MAX_TOKENS, quality_v2_primary_metric, quality_v2_scorer_registry
from document_kv_cache.selective_recompute import INFOFLOW_KV_RATIOS

PROFILE = "qwen3:4b-instruct"
FULL, VANILLA, KV_PACKET, ATTUNER = "full_prefill", "vanilla_prefill", "kv_packet", "attuner"
F1 = {"hotpotqa": "f1", "musique": "answer_f1"}
INFOFLOW = tuple(method.value for method in INFOFLOW_KV_RATIOS)
SHARED = (VANILLA, *(method.value for method in VANILLA_PAYLOAD_METHODS if method.value != ATTUNER))


def check_arms(arms: Sequence[str]) -> None:
    cached = [arm for arm in arms if arm != FULL]
    if not cached or len(set(arms)) != len(arms):
        raise ValueError("name at least one cache method, and each arm once")
    if not set(cached) <= set(SHARED) and cached not in ([ATTUNER], [KV_PACKET]):
        raise ValueError("Attuner reads another checkpoint and KV Packet other payloads; run each as the only cache method")
    if ATTUNER in cached and FULL in arms:
        raise ValueError("full prefill is served by the base model, not by Attuner's checkpoint")


def write_handoffs(generator: Any, examples_jsonl: Path, dataset: str, methods: Sequence[str], directory: Path, *, adapter: Any = None) -> dict[str, BenchmarkHandoffManifest]:
    """Each method's handoffs for these examples."""

    source = KV_PACKET if KV_PACKET in methods else VANILLA
    result = generate_benchmark_handoff_bundles(
        examples_jsonl, output_dir=directory / source, generator=generator, layout=layout_for_model(PROFILE, dtype="bfloat16"), dataset=dataset, cache_method=source,
        segment_per_document=True, payload_chunk_checksums=True, model_revision=generator.model_revision, tokenizer_id=generator.tokenizer_id,
        tokenizer_revision=generator.tokenizer_revision, generator_version=generator.generator_version,
    )
    # The shard repeats the payloads' bytes and is not read again.
    Path(result.shard_uri).unlink()
    questions = {example.example_id: example.query for example in load_benchmark_jsonl(examples_jsonl, dataset=dataset)}
    manifests = {source: result.manifest}
    for method in methods:
        if method not in manifests:
            manifests[method], _ = derive_benchmark_handoffs(
                result.manifest, cache_method=method, output_dir=directory / method, adapter_identity=adapter if method == ATTUNER else None,
                question_token_ids=(lambda _dataset, example_id: generator.tokenizer(questions[example_id], add_special_tokens=False)["input_ids"]) if method in INFOFLOW else None,
            )
    return {method: manifests[method] for method in methods}


def scores(example: Any, text: str) -> dict[str, float]:
    context = DatasetScoreContext(dataset=example.dataset, example_id=example.example_id, output_text=text, references=example.references, metadata=example.metadata)
    values = quality_v2_scorer_registry().get(example.dataset).score_output(context)[1]
    return {"score": float(values[quality_v2_primary_metric(example.dataset)]), "f1": float(values[F1[example.dataset]])}


@dataclass(frozen=True)
class Batch:
    directory: Path
    examples: Sequence[Any]
    prompts: Mapping[str, list[int]]
    transfers: Mapping[tuple[str, str], Mapping[str, Any]]


def prepared(generator: Any, lines: Sequence[str], *, dataset: str, arms: Sequence[str], work: Path, batch: int, adapter: Any = None) -> Iterator[Batch]:
    """Each batch's prompts and handoffs."""

    methods = [arm for arm in arms if arm != FULL]
    wrap = generator.wrap_text if KV_PACKET in methods else None
    for start in range(0, len(lines), batch):
        directory = work / f"batch-{start}"
        directory.mkdir(parents=True)
        examples_jsonl = directory / "examples.jsonl"
        examples_jsonl.write_text("".join(f"{line}\n" for line in lines[start : start + batch]), encoding="utf-8")
        examples = load_benchmark_jsonl(examples_jsonl, dataset=dataset)
        prompts = {}
        for kind, wrapper in ((KV_PACKET, wrap), (FULL, None)):
            if kind != KV_PACKET or wrap is not None:
                prompts |= {(kind, e.example_id): list(generator.tokenizer(benchmark_served_prompt(e, wrap_document=wrapper), add_special_tokens=False)["input_ids"]) for e in examples}
        # The request carries the whole prompt, which is what Cachet's vLLM provider requires.
        transfers = {
            (method, entry.example_id): {**entry.kv_transfer_params(), DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM: "logical"}
            for method, manifest in write_handoffs(generator, examples_jsonl, dataset, methods, directory, adapter=adapter).items()
            for entry in manifest.entries
        }
        yield Batch(directory, examples, prompts, transfers)


def one_ahead(items: Iterator[Batch]) -> Iterator[Batch]:
    """The batches in order, the next one prepared on one other thread, which alone uses the generator and its tokenizer."""

    with ThreadPoolExecutor(1) as pool:
        upcoming = pool.submit(next, items, None)
        while (item := upcoming.result()) is not None:
            upcoming = pool.submit(next, items, None)
            yield item


def serve(llm: Any, batches: Iterator[Batch], *, arms: Sequence[str], sampling: Any, max_model_len: int) -> Iterator[dict[str, Any]]:
    """One row per example and arm. vLLM would cut an answer short at ``max_model_len`` without an error, so a prompt must leave room for a whole one."""

    for batch in one_ahead(batches):
        if any(len(prompt) + QUALITY_V2_MAX_TOKENS > max_model_len for prompt in batch.prompts.values()):
            raise SystemExit(f"a prompt leaves no room for a whole answer in {max_model_len} tokens")
        for example in batch.examples:
            for arm in arms:
                prompt = batch.prompts[KV_PACKET if arm == KV_PACKET else FULL, example.example_id]
                request = {"prompt_token_ids": prompt, "cache_salt": f"{example.example_id}-{arm}"}
                answer = llm.generate([request], sampling(batch.transfers.get((arm, example.example_id))), use_tqdm=False)[0].outputs[0]
                yield {
                    "example_id": example.example_id, "arm": arm, **scores(example, answer.text), "output_tokens": len(answer.token_ids),
                    "answer_sha256": hashlib.sha256(answer.text.encode("utf-8")).hexdigest(),
                }
        shutil.rmtree(batch.directory)


def served_as_asked(telemetry: Sequence[Mapping[str, Any]], arms: Sequence[str], examples: int) -> dict[str, Any]:
    """Loads and recomputed tokens per method; an error unless every request did what its method says."""

    loads, recomputes = Counter(), Counter()
    share: dict[str, list[float]] = {}
    for record in telemetry:
        if record.get("event") == "load_request" and record.get("success"):
            loads[record["cache_state_attestation"]["cache_method"]] += 1
        elif "recomputed_tokens" in record and record.get("success"):
            recomputes[record["cache_method"]] += 1
            share.setdefault(record["cache_method"], []).append(record["recomputed_tokens"] / record["context_tokens"])
    for arm in arms:
        if arm == FULL:
            continue
        recomputed = examples if arm in INFOFLOW or arm == "cacheblend" else 0
        if (loads[arm], recomputes[arm]) != (examples, recomputed):
            raise SystemExit(f"{arm}: {loads[arm]} loads and {recomputes[arm]} recomputations for {examples} examples")
    return {"loads": dict(loads), "recomputations": dict(recomputes), "recomputed_share": {arm: [min(values), max(values)] for arm, values in share.items()}}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=sorted(F1))
    parser.add_argument("--input-jsonl", required=True, type=Path)
    parser.add_argument("--end", type=int)
    parser.add_argument("--arms", required=True, help="comma-separated; attuner and kv_packet each as the only cache method")
    parser.add_argument("--served-model", required=True, help="the base model, or Attuner's merged checkpoint")
    parser.add_argument("--served-revision")
    parser.add_argument("--work-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--telemetry-jsonl", required=True, type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--max-model-len", type=int, default=8704)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    args = parser.parse_args(argv)
    arms = args.arms.split(",")
    check_arms(arms)
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    os.environ["DOCUMENT_KV_COLD_LOAD_STRATEGY"] = "serial"
    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm_kv_injection.vllm_transfer_config import document_kv_transfer_config

    from document_kv_cache.attuner import read_reader_adapter_sidecar

    if KV_PACKET in arms:
        from document_kv_cache.kv_packet import build_kv_packet_chunk_generator as build
    else:
        from document_kv_cache.transformers_generator import build_pre_rope_transformers_kv_chunk_generator as build
    llm = LLM(
        model=args.served_model, revision=args.served_revision, tokenizer_revision=args.served_revision, dtype="bfloat16", max_model_len=args.max_model_len,
        max_num_batched_tokens=args.max_model_len, max_num_seqs=1, block_size=16, enforce_eager=True, gpu_memory_utilization=args.gpu_memory_utilization,
        kv_transfer_config=KVTransferConfig(**document_kv_transfer_config(telemetry_jsonl=str(args.telemetry_jsonl))),
    )
    lines = [line for line in args.input_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()][: args.end]
    batches = prepared(
        build(), lines, dataset=args.dataset, arms=arms, work=args.work_dir, batch=args.batch, adapter=read_reader_adapter_sidecar(args.served_model) if ATTUNER in arms else None,
    )

    def sampling(transfer: Mapping[str, Any] | None) -> Any:
        return SamplingParams(temperature=0, max_tokens=QUALITY_V2_MAX_TOKENS, extra_args=None if transfer is None else {"kv_transfer_params": transfer})

    with args.output.open("w", encoding="utf-8") as handle:
        for row in serve(llm, batches, arms=arms, sampling=sampling, max_model_len=args.max_model_len):
            handle.write(json.dumps(row) + "\n")
            handle.flush()
    telemetry = [json.loads(line) for line in args.telemetry_jsonl.read_text(encoding="utf-8").splitlines()]
    checked = {"examples": len(lines), "arms": arms, **served_as_asked(telemetry, arms, len(lines))}
    args.output.with_name("checked.json").write_text(json.dumps(checked, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
