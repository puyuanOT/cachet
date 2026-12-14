"""Build the BF16 latency inputs: exact-length Quality v2 prompts at 8K, 16K, and 32K tokens.

Usage, from the repository root with transformers and the pinned Qwen3 tokenizer:

    python benchmarks/appendix/vllm-0300-bf16-latency/build_latency_inputs.py \\
        --source hotpotqa=PATH --source musique=PATH --source niah=PATH --source biography=PATH \\
        --tokenizer PATH --output-dir DIR --plan-json PATH

For each dataset, the 32 source examples with the lowest SHA-256 of
``cachet.bf16_latency.selection.v1:<dataset>:<example_id>`` are used for every
target; NIAH draws from its 8K grid cells. An example's documents become one
whitespace-normalized text, which is cut at word boundaries into 4, 8, or 16
consecutive parts, one document each. Each part ends in at least one ``" x"``
(one Qwen3 token) and is padded with more so that the logical prompt is exactly
8,192, 16,384, or 32,768 tokens. Words that do not fit a target are dropped from
the end first.

Every row is checked after the release benchmark's dataset preparation: its
logical prompt has exactly the target's tokens, its Vanilla and KV Packet cache
segments compose to their prompts, and its KV Packet prompt is the logical prompt
plus 16 placeholder slots per document. The plan lists the inputs with their
SHA-256 digests and the 24 jobs that serve them.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import (
    BenchmarkDocumentWrap,
    BenchmarkExample,
    benchmark_cache_prefix_segments,
    benchmark_served_prompt,
    build_prefill_prompt,
)
from document_kv_cache.dataset_prep import convert_v1_jsonl
from document_kv_cache.quality_v2 import quality_v2_scorer_registry

PLAN_RECORD_TYPE = "cachet.bf16_latency.campaign_plan.v1"
SELECTION_DOMAIN = "cachet.bf16_latency.selection.v1"
TRANSFORMATION = "cachet.bf16_latency.tiled_padded_context.v1"
DATASETS = ("hotpotqa", "musique", "niah", "biography")
EXAMPLES_PER_DATASET = 32
# Logical prompt tokens and the documents each prompt is cut into.
TARGETS = {8192: 4, 16384: 8, 32768: 16}
# Concurrency levels whose KV cache and per-request payload staging fit one L4 in BF16.
CONCURRENCY = {8192: (1, 2, 4), 16384: (1, 2), 32768: (1,)}
METHODS = ("kv_packet", "vanilla")
REPEATS = 2
WARMUPS = 1
FORCED_OUTPUT_TOKENS = 256
FILLER = " x"
WRAP = BenchmarkDocumentWrap(placeholder="<|fim_pad|>", header_slots=8, trailer_slots=8)
NIAH_SOURCE_CELL_TARGET = "8192"
DROPPED_NIAH_METADATA = (
    "context_token_target",
    "needle_paragraph_index",
    "needle_position",
    "needle_text",
    "niah_cell_id",
    "prompt_tokens",
)
MAX_ITERATIONS = 60


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _selection_rank(dataset: str, example_id: str) -> str:
    return _sha256_bytes(f"{SELECTION_DOMAIN}:{dataset}:{example_id}".encode())


def _source_words(row: Mapping[str, Any]) -> list[str]:
    parts: list[str] = []
    for document in row["documents"]:
        if isinstance(document, str):
            parts.append(document)
            continue
        text = document.get("text")
        if text is None and "chunks" in document:
            text = "".join(chunk if isinstance(chunk, str) else str(chunk.get("text", "")) for chunk in document["chunks"])
        parts.extend(value for value in (document.get("title"), text) if value)
    return " ".join(parts).split()


def select_sources(rows: Sequence[Mapping[str, Any]], dataset: str) -> list[Mapping[str, Any]]:
    eligible = [
        row
        for row in rows
        if dataset != "niah" or (row.get("metadata") or {}).get("context_token_target") == NIAH_SOURCE_CELL_TARGET
    ]
    chosen = sorted(eligible, key=lambda row: _selection_rank(dataset, str(row["example_id"])))[:EXAMPLES_PER_DATASET]
    if len(chosen) != EXAMPLES_PER_DATASET:
        raise ValueError(f"{dataset} has fewer than {EXAMPLES_PER_DATASET} eligible source examples")
    return chosen


def latency_record(row: Mapping[str, Any], target: int, words: Sequence[str], pads: Sequence[int]) -> dict[str, Any]:
    count = TARGETS[target]
    if len(words) < count:
        raise ValueError(f"{row['example_id']} has fewer words than documents")
    bounds = [round(index * len(words) / count) for index in range(count + 1)]
    documents = [
        {
            "document_id": f"{row['example_id']}-latency-{target}-{index + 1:02d}",
            "title": f"Part {index + 1} of {count}",
            "text": " ".join(words[bounds[index] : bounds[index + 1]]) + FILLER * pads[index],
        }
        for index in range(count)
    ]
    metadata = {key: value for key, value in (row.get("metadata") or {}).items() if key not in DROPPED_NIAH_METADATA}
    metadata.update(
        {
            "latency_context_tokens": str(target),
            "latency_segments": str(count),
            "latency_source_example_id": str(row["example_id"]),
            "latency_transformation": TRANSFORMATION,
        }
    )
    return {**row, "documents": documents, "example_id": f"{row['example_id']}-latency-{target}", "metadata": metadata}


class Checker:
    """Prepares rows as the release benchmark does and counts their prompt tokens."""

    def __init__(self, tokenizer_path: str, scratch: Path):
        from transformers import AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        self.registry = quality_v2_scorer_registry()
        self.scratch = scratch
        self.placeholder = self._ids(WRAP.placeholder)
        if len(self.placeholder) != 1:
            raise ValueError("the placeholder must be one token")

    def _ids(self, text: str) -> list[int]:
        return list(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def prepare(self, record: Mapping[str, Any], dataset: str) -> BenchmarkExample:
        raw, prepared = self.scratch / "raw.jsonl", self.scratch / "prepared.jsonl"
        raw.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        convert_v1_jsonl(raw, prepared, dataset)
        (example,) = load_benchmark_jsonl(prepared)
        return example

    def logical_tokens(self, example: BenchmarkExample) -> int:
        return len(self._ids(build_prefill_prompt(example, scorer=self.registry.get(example.dataset))))

    def verify(self, example: BenchmarkExample, target: int) -> None:
        scorer = self.registry.get(example.dataset)
        logical = self._ids(build_prefill_prompt(example, scorer=scorer))
        served = self._ids(benchmark_served_prompt(example, scorer=scorer, wrap_document=WRAP.wrap_text))
        if len(logical) != target:
            raise ValueError(f"{example.example_id} has {len(logical)} logical tokens, not {target}")
        for label, segments, prompt in (
            ("vanilla", benchmark_cache_prefix_segments(example, scorer=scorer), logical),
            ("kv_packet", benchmark_cache_prefix_segments(example, scorer=scorer, wrap_document=WRAP.wrap_text), served),
        ):
            pieces = [token for _, text in segments for token in self._ids(text)]
            if prompt[: len(pieces)] != pieces:
                raise ValueError(f"{example.example_id} {label} segments do not compose to the prompt")
        slots = (WRAP.header_slots + WRAP.trailer_slots) * len(example.documents)
        if [token for token in served if token != self.placeholder[0]] != logical or len(served) - len(logical) != slots:
            raise ValueError(f"{example.example_id} KV Packet prompt is not the logical prompt plus its slots")


def build_example(checker: Checker, row: Mapping[str, Any], dataset: str, target: int) -> dict[str, Any]:
    """Return the row cut and padded so its prepared logical prompt has exactly ``target`` tokens."""

    count = TARGETS[target]
    words = _source_words(row)
    # Every part ends in filler so that each added unit adds exactly one token; a
    # part ending in punctuation would otherwise merge with the next line break.
    floor = [1] * count
    pads = list(floor)
    for _ in range(MAX_ITERATIONS):
        record = latency_record(row, target, words, pads)
        example = checker.prepare(record, dataset)
        total = checker.logical_tokens(example)
        if total == target:
            checker.verify(example, target)
            return record
        if total > target and pads == floor:
            words = words[: len(words) - max(1, (total - target) * 2 // 3)]
        elif pads == floor:
            base, extra = divmod(target - total, count)
            pads = [1 + base + (index < extra) for index in range(count)]
        else:
            pads[-1] += target - total
            if pads[-1] < 1:
                raise ValueError(f"{row['example_id']} cannot reach {target} tokens")
    raise ValueError(f"{row['example_id']} did not reach {target} tokens in {MAX_ITERATIONS} iterations")


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build(sources: Mapping[str, Path], tokenizer_path: str, output_dir: Path) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    inputs, selected = [], {}
    with tempfile.TemporaryDirectory() as scratch:
        checker = Checker(tokenizer_path, Path(scratch))
        for dataset in DATASETS:
            rows = select_sources(_read_jsonl(sources[dataset]), dataset)
            selected[dataset] = [str(row["example_id"]) for row in rows]
            for target, count in TARGETS.items():
                records = [build_example(checker, row, dataset, target) for row in rows]
                data = "".join(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n" for record in records).encode("utf-8")
                name = f"{dataset}-{target}.jsonl"
                (output_dir / name).write_bytes(data)
                inputs.append(
                    {
                        "dataset": dataset,
                        "context_tokens": target,
                        "documents_per_example": count,
                        "examples": len(records),
                        "file": name,
                        "sha256": _sha256_bytes(data),
                    }
                )
    jobs = [
        {
            "job_id": f"{method}-{item['dataset']}-{item['context_tokens'] // 1024}k",
            "method": method,
            "dataset": item["dataset"],
            "context_tokens": item["context_tokens"],
            "concurrency": list(CONCURRENCY[item["context_tokens"]]),
            "input_sha256": item["sha256"],
        }
        for item in inputs
        for method in METHODS
    ]
    return {
        "record_type": PLAN_RECORD_TYPE,
        "selection": {"domain": SELECTION_DOMAIN, "examples_per_dataset": EXAMPLES_PER_DATASET, "example_ids": selected},
        "sources": {dataset: _sha256_bytes(sources[dataset].read_bytes()) for dataset in DATASETS},
        "transformation": {
            "id": TRANSFORMATION,
            "documents_per_target": {str(target): count for target, count in TARGETS.items()},
            "filler": FILLER,
            "kv_packet_slots_per_document": WRAP.header_slots + WRAP.trailer_slots,
        },
        "serving": {
            "concurrency": {str(target): list(levels) for target, levels in CONCURRENCY.items()},
            "repeats": REPEATS,
            "warmups_per_arm": WARMUPS,
            "forced_output_tokens": FORCED_OUTPUT_TOKENS,
        },
        "inputs": inputs,
        "jobs": jobs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", action="append", required=True, help="dataset=path of a Quality v2 input JSONL")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--plan-json", type=Path, required=True)
    args = parser.parse_args(argv)
    sources = {}
    for spec in args.source:
        dataset, _, path = spec.partition("=")
        sources[dataset] = Path(path)
    if set(sources) != set(DATASETS):
        raise SystemExit(f"--source must name each of {', '.join(DATASETS)}")
    plan = build(sources, args.tokenizer, args.output_dir)
    args.plan_json.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({item["file"]: item["sha256"] for item in plan["inputs"]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
