"""Build Attuner's training inputs and the canary's token inputs with Cachet's own prompt code.

Usage:

    PYTHONPATH=src python benchmarks/appendix/attuner-quality-v2-canary/build_training_data.py \
        --output-dir DIR --canary-inputs DIR

Runs on CPU with transformers (tokenizer only), huggingface_hub, and pyarrow.

- Training examples come from train splits the Quality v2 protocol never
  evaluates on: HotpotQA's distractor train files and MuSiQue's answerable train
  file. Each contributes ``TRAIN_EXAMPLES`` examples sampled with
  ``random.Random(SAMPLE_SEED).sample`` of its sorted example ids, kept in file
  order. NIAH and Biography are not trained: their examples have one document, so
  Vanilla KV's cached prefix already equals full prefill's.
- Every prompt is the Quality v2 prompt Cachet serves, and every example's cached
  prefix is tiled into Vanilla KV's per-document segments (the system prompt
  rides on the first document). Each segment is tokenized alone, and the segments
  must compose to an exact leading prefix of the served prompt's tokens, the check
  Cachet's handoff generation applies before writing an artifact.

Writes, per dataset, ``<name>.jsonl`` (the Cachet rows), ``<name>.tokens.npz``
(prompt tokens and segment ends), and ``<name>.ids.json``; plus ``manifest.json``
with sources, counts, token statistics, and SHA-256s. Nothing here is committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import tempfile
from pathlib import Path
from typing import Any, Iterable

from document_kv_cache.benchmark_dataset_sources import stage_hotpotqa_parquet, stage_musique_jsonl
from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import benchmark_cache_prefix_segments, build_prefill_prompt
from document_kv_cache.model_profiles import QWEN3_4B_INSTRUCT_HF_MODEL_ID, QWEN3_4B_INSTRUCT_HF_REVISION

TRAIN_EXAMPLES = 4000
SAMPLE_SEED = 260936722
HOTPOTQA = ("hotpotqa/hotpot_qa", "1908d6afbbead072334abe2965f91bd2709910ab",
            ("distractor/train-00000-of-00002.parquet", "distractor/train-00001-of-00002.parquet"))
MUSIQUE = ("voidful/MuSiQue", "a7d9f9adf6191604fc67cde318ee1a86fcf7babc", "musique_ans_v1.0_train.jsonl")
MUSIQUE_TRAIN_SHA256 = "83a75b1e11e4e9bb8f8308e72ac40ca617ae4431b3a0d955b61cab259248490a"
CANARY = {"hotpotqa": 200, "musique": 200, "biography": 200, "niah": 54}
CANARY_SHA256 = {
    "biography": "8996bd76ed7b86c0f82a6eccdedaef1e37c5f2bcdbe359c787feb1dea9f03168",
    "hotpotqa": "c871d8536c48e8db5e39e2215ae5e9eb37260dbc4eb871816e2049f1863ae2dc",
    "musique": "f1404c3ccef4b1df8954525efc95f09ce26e4cbf39747372c06f452fd9d13c6a",
    "niah": "d6c2c9d988e1417c1434cc565602a4b2c4334f87808e96e7eed98caad69f2c39",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sample_ids(ids: list[str]) -> set[str]:
    if len(set(ids)) != len(ids):
        raise ValueError("example ids must be unique")
    return set(random.Random(SAMPLE_SEED).sample(sorted(ids), TRAIN_EXAMPLES))


def example_tokens(tokenizer: Any, example: Any) -> tuple[list[int], list[int]]:
    """The served prompt's tokens and the cumulative end of each Vanilla segment."""

    prompt = tokenizer(build_prefill_prompt(example), add_special_tokens=False)["input_ids"]
    ends, cursor = [], 0
    for _chunk_id, text in benchmark_cache_prefix_segments(example):
        segment = tokenizer(text, add_special_tokens=False)["input_ids"]
        if prompt[cursor:cursor + len(segment)] != segment:
            raise ValueError(f"{example.dataset}/{example.example_id}: segments do not compose to a prefix of the served prompt")
        cursor += len(segment)
        ends.append(cursor)
    if cursor >= len(prompt):
        raise ValueError(f"{example.dataset}/{example.example_id}: no live suffix after the cached prefix")
    return prompt, ends


def write_dataset(output: Path, name: str, rows: list[dict[str, Any]], tokenizer: Any) -> dict[str, Any]:
    import numpy as np

    jsonl = output / f"{name}.jsonl"
    jsonl.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    examples = load_benchmark_jsonl(jsonl)
    tokens, offsets, ends, end_offsets = [], [0], [], [0]
    for example in examples:
        prompt, segment_ends = example_tokens(tokenizer, example)
        tokens.extend(prompt)
        offsets.append(len(tokens))
        ends.extend(segment_ends)
        end_offsets.append(len(ends))
    np.savez(output / f"{name}.tokens.npz", tokens=np.asarray(tokens, dtype=np.int32), offsets=np.asarray(offsets, dtype=np.int64),
             segment_ends=np.asarray(ends, dtype=np.int32), segment_offsets=np.asarray(end_offsets, dtype=np.int64))
    ids = [example.example_id for example in examples]
    (output / f"{name}.ids.json").write_text(json.dumps(ids), encoding="utf-8")
    lengths = np.diff(np.asarray(offsets))
    segments = np.diff(np.asarray(end_offsets))
    return {
        "examples": len(ids),
        "ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest(),
        "jsonl_sha256": sha256_file(jsonl),
        "tokens_sha256": sha256_file(output / f"{name}.tokens.npz"),
        "prompt_tokens": {"mean": round(float(lengths.mean()), 1), "max": int(lengths.max()), "total": int(lengths.sum())},
        "segments_per_example": {"mean": round(float(segments.mean()), 1), "max": int(segments.max())},
    }


def train_rows(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = list(rows)
    chosen = sample_ids([str(row["example_id"]) for row in rows])
    out = [row for row in rows if str(row["example_id"]) in chosen]
    for row in out:
        row["metadata"] = {**row.get("metadata", {}), "split": "train", "attuner_training": "true"}
    return out


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def main() -> int:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--canary-inputs", type=Path, required=True, help="directory with the staged Quality v2 inputs")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(QWEN3_4B_INSTRUCT_HF_MODEL_ID, revision=QWEN3_4B_INSTRUCT_HF_REVISION, use_fast=True)
    hotpot_files = [Path(hf_hub_download(HOTPOTQA[0], name, repo_type="dataset", revision=HOTPOTQA[1], cache_dir=args.cache_dir)) for name in HOTPOTQA[2]]
    musique_file = Path(hf_hub_download(MUSIQUE[0], MUSIQUE[2], repo_type="dataset", revision=MUSIQUE[1], cache_dir=args.cache_dir))
    if sha256_file(musique_file) != MUSIQUE_TRAIN_SHA256:
        raise SystemExit("MuSiQue train file differs from the official SHA-256")
    manifest: dict[str, Any] = {
        "tokenizer": {"id": QWEN3_4B_INSTRUCT_HF_MODEL_ID, "revision": QWEN3_4B_INSTRUCT_HF_REVISION},
        "sample_seed": SAMPLE_SEED,
        "sources": {
            "hotpotqa": {"repo": HOTPOTQA[0], "revision": HOTPOTQA[1], "files": {path.name: sha256_file(path) for path in hotpot_files}},
            "musique": {"repo": MUSIQUE[0], "revision": MUSIQUE[1], "file_sha256": MUSIQUE_TRAIN_SHA256},
        },
        "train": {},
        "canary": {},
    }
    with tempfile.TemporaryDirectory() as scratch:
        staged, excluded = [], []
        for index, path in enumerate(hotpot_files):
            table = pq.read_table(path)
            answers = table.column("answer").to_pylist()
            keep = [bool(answer.strip()) and answer == answer.strip() for answer in answers]
            excluded += [row_id for row_id, kept in zip(table.column("id").to_pylist(), keep, strict=True) if not kept]
            filtered = Path(scratch) / f"hotpotqa-{index}.parquet"
            pq.write_table(table.filter(pa.array(keep)), filtered)
            target = Path(scratch) / f"hotpotqa-{index}.jsonl"
            stage_hotpotqa_parquet(filtered, target)
            staged.extend(read_jsonl(target))
        manifest["sources"]["hotpotqa"]["excluded_untrimmed_answers"] = len(excluded)
        manifest["train"]["hotpotqa"] = write_dataset(output, "train-hotpotqa", train_rows(staged), tokenizer)
        target = Path(scratch) / "musique.jsonl"
        stage_musique_jsonl(musique_file, target)
        manifest["train"]["musique"] = write_dataset(output, "train-musique", train_rows(read_jsonl(target)), tokenizer)
    for name, count in CANARY.items():
        source = args.canary_inputs / f"{name}.jsonl"
        if sha256_file(source) != CANARY_SHA256[name]:
            raise SystemExit(f"{source} differs from the staged Quality v2 input")
        manifest["canary"][name] = write_dataset(output, f"canary-{name}", read_jsonl(source)[:count], tokenizer)
    for name in ("hotpotqa", "musique"):
        canary_ids = set(json.loads((output / f"canary-{name}.ids.json").read_text()))
        train_ids = set(json.loads((output / f"train-{name}.ids.json").read_text()))
        if canary_ids & train_ids:
            raise SystemExit(f"{name}: training and canary examples overlap")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True), encoding="utf-8")
    print(json.dumps({key: {name: {k: v for k, v in entry.items() if k in ("examples", "prompt_tokens", "segments_per_example")}
                            for name, entry in manifest[key].items()} for key in ("train", "canary")}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
