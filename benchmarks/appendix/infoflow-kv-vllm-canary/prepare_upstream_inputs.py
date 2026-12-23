"""Write the canary's prompts as token ids, cut where Cachet cuts them, for ``upstream_reference.py``.

    python prepare_upstream_inputs.py --tokenizer-dir QWEN3_4B_INSTRUCT --dataset hotpotqa \
        --input-jsonl hotpotqa.jsonl --limit 100 --output hotpotqa-tokens.jsonl
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import benchmark_cache_prefix_segments, build_prefill_prompt
from document_kv_cache.quality_v2 import quality_v2_scorer_registry

BLOCK_SIZE = 16


def token_row(example, scorer, tokenize) -> dict:
    """The prompt's cached segments through the last whole block, the rest of the prompt, and the question alone."""

    prompt = tokenize(build_prefill_prompt(example, scorer=scorer))
    segments = [tokenize(text) for _, text in benchmark_cache_prefix_segments(example, scorer=scorer)]
    stored = sum(len(segment) for segment in segments)
    if [token for segment in segments for token in segment] != prompt[:stored]:
        raise ValueError(f"{example.example_id}: the segments' tokens are not the prompt's prefix")
    cached = stored // BLOCK_SIZE * BLOCK_SIZE
    segments[-1] = segments[-1][: len(segments[-1]) - (stored - cached)]
    if not segments[-1]:
        raise ValueError(f"{example.example_id}: the last document is shorter than one block")
    return {
        "dataset": example.dataset, "example_id": example.example_id, "segments": segments, "rest": prompt[cached:],
        "question": tokenize(example.query),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    scorer = quality_v2_scorer_registry().get(args.dataset)
    rows = [
        token_row(example, scorer, lambda text: tokenizer(text, add_special_tokens=False).input_ids)
        for example in load_benchmark_jsonl(args.input_jsonl, dataset=args.dataset, limit=args.limit)
    ]
    Path(args.output).write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
