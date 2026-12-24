"""Build the development examples that loader and method changes are checked on, on CPU.

    PYTHONPATH=src python development_inputs.py --output-dir DIR --test-inputs QUALITY_V2_DIR

No Quality v2 test example may be used to choose a change, so these stand in for the test set:

- 1,000 HotpotQA and 1,000 MuSiQue questions from the training splits Attuner's adapters were
  trained on. The 4,000 of each that trained them are left out, by id and by question, and so
  is every question that a test set also asks. Later training must leave these out too.
- 300 NIAH prompts from Quality v2's own builder with a new seed, over training-split
  paragraphs, so their lengths, depths, and wording match the test set's and their numbers do
  not.

Needs transformers (tokenizer only), huggingface_hub, and pyarrow. Writes one JSONL per dataset
and prints their SHA-256; the files stay off the repository.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import re
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

SEED = 20261224
EXAMPLES = {"hotpotqa": 1000, "musique": 1000, "niah": 300}
TRAINING_BUILDER = Path(__file__).resolve().parents[1] / "attuner-quality-v2-canary" / "build_training_data.py"


def question(row: Mapping[str, Any]) -> str:
    return re.sub(r"\W+", " ", str(row["query"]).lower()).strip()


def choose(rows: Sequence[dict[str, Any]], trained_ids: set[str], tested_questions: set[str], count: int) -> list[dict[str, Any]]:
    """``count`` seeded examples, in file order, that trained no adapter and whose question no test set asks."""

    used = tested_questions | {question(row) for row in rows if str(row["example_id"]) in trained_ids}
    eligible = sorted(str(row["example_id"]) for row in rows if str(row["example_id"]) not in trained_ids and question(row) not in used)
    chosen = set(random.Random(SEED).sample(eligible, count))
    return [{**row, "metadata": {**row.get("metadata", {}), "split": "development"}} for row in rows if str(row["example_id"]) in chosen]


def paragraphs(rows: Iterable[Mapping[str, Any]]) -> Iterable[str]:
    for row in rows:
        for document in row["documents"]:
            yield document["text"] if "text" in document else "".join(chunk["text"] if isinstance(chunk, Mapping) else str(chunk) for chunk in document["chunks"])


def write(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows), encoding="utf-8")
    print(f"{path.name}: {len(rows)} examples, SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


def training_splits(training: Any, cache_dir: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Every row of the two training splits, staged as Attuner's training data was."""

    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    from document_kv_cache.benchmark_dataset_sources import stage_hotpotqa_parquet, stage_musique_jsonl

    repo, revision, names = training.HOTPOTQA
    hotpotqa: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as scratch:
        for name in names:
            table = pq.read_table(hf_hub_download(repo, name, repo_type="dataset", revision=revision, cache_dir=cache_dir))
            kept = [bool(answer.strip()) and answer == answer.strip() for answer in table.column("answer").to_pylist()]
            pq.write_table(table.filter(pa.array(kept)), Path(scratch) / "part.parquet")
            stage_hotpotqa_parquet(Path(scratch) / "part.parquet", Path(scratch) / "part.jsonl")
            hotpotqa += training.read_jsonl(Path(scratch) / "part.jsonl")
        repo, revision, name = training.MUSIQUE
        source = Path(hf_hub_download(repo, name, repo_type="dataset", revision=revision, cache_dir=cache_dir))
        if training.sha256_file(source) != training.MUSIQUE_TRAIN_SHA256:
            raise SystemExit("MuSiQue's training file differs from the official SHA-256")
        stage_musique_jsonl(source, Path(scratch) / "musique.jsonl")
        return {"hotpotqa": hotpotqa, "musique": training.read_jsonl(Path(scratch) / "musique.jsonl")}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--test-inputs", required=True, type=Path, help="directory with Quality v2's staged hotpotqa.jsonl and musique.jsonl")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)

    from document_kv_cache.benchmark_dataset_sources import _pinned_niah_token_counter
    from document_kv_cache.quality_v2 import build_quality_v2_niah_records

    spec = importlib.util.spec_from_file_location("build_training_data", TRAINING_BUILDER)
    assert spec is not None and spec.loader is not None
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    splits = training_splits(training, args.cache_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tested = {question(row) for name in splits for row in training.read_jsonl(args.test_inputs / f"{name}.jsonl")}
    for name, rows in splits.items():
        write(args.output_dir / f"{name}.jsonl", choose(rows, training.sample_ids([str(row["example_id"]) for row in rows]), tested, EXAMPLES[name]))
    pool = [paragraph for rows in splits.values() for row in random.Random(SEED).sample(rows, 2000) for paragraph in paragraphs([row])]
    write(args.output_dir / "niah.jsonl", build_quality_v2_niah_records(pool, count_tokens=_pinned_niah_token_counter(), item_count=EXAMPLES["niah"], seed=SEED))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
