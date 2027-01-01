"""Build Attuner's larger training sets on CPU: 16,000 examples per dataset, of which 4,000 are the ones it trained on before.

    PYTHONPATH=src python training_inputs.py --output-dir DIR --development DIR --test-inputs QUALITY_V2_DIR

The 12,000 added per dataset are drawn with a new seed from the same training splits. No
development example is among them, by id or by question, and no question that a Quality v2
test set asks. Prompts, segments, and file formats are ``build_training_data.py``'s, so the trainer
reads both sizes alike. The added examples also get a file of their own, which is what still needs
teacher answers.

Needs transformers (tokenizer only), huggingface_hub, and pyarrow. Nothing it writes is committed.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import re
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

SEED = 20261230
ADDED = 12000
DATASETS = ("hotpotqa", "musique")
TRAINING_BUILDER = Path(__file__).resolve().parents[1] / "attuner-quality-v2-canary" / "build_training_data.py"


def question(row: Mapping[str, Any]) -> str:
    return re.sub(r"\W+", " ", str(row["query"]).lower()).strip()


def choose(rows: Sequence[dict[str, Any]], trained: set[str], held_out: Sequence[Mapping[str, Any]], count: int = ADDED) -> set[str]:
    """``count`` seeded ids that are neither trained on already nor held out, by id or by question."""

    ids, questions = {str(row["example_id"]) for row in held_out}, {question(row) for row in held_out}
    eligible = sorted(str(row["example_id"]) for row in rows if str(row["example_id"]) not in trained | ids and question(row) not in questions)
    return set(random.Random(SEED).sample(eligible, count))


def training_splits(training: Any, cache_dir: Path | None) -> dict[str, list[dict[str, Any]]]:
    """Every row of the two training splits, staged as ``build_training_data.py`` stages them."""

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
    parser.add_argument("--development", required=True, type=Path, help="directory with the development hotpotqa.jsonl and musique.jsonl")
    parser.add_argument("--test-inputs", required=True, type=Path, help="directory with Quality v2's staged hotpotqa.jsonl and musique.jsonl")
    parser.add_argument("--cache-dir", type=Path)
    args = parser.parse_args(argv)
    from transformers import AutoTokenizer

    spec = importlib.util.spec_from_file_location("build_training_data", TRAINING_BUILDER)
    assert spec is not None and spec.loader is not None
    training = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(training)
    plan = json.loads(Path(__file__).with_name("campaign-plan.json").read_text(encoding="utf-8"))
    for name in DATASETS:
        if training.sha256_file(args.development / f"{name}.jsonl") != plan["development"]["inputs_sha256"][f"{name}.jsonl"]:
            raise SystemExit(f"the development {name}.jsonl differs from the plan's")
    held_out = [row for name in DATASETS for folder in (args.development, args.test_inputs) for row in training.read_jsonl(folder / f"{name}.jsonl")]
    tokenizer = AutoTokenizer.from_pretrained(training.QWEN3_4B_INSTRUCT_HF_MODEL_ID, revision=training.QWEN3_4B_INSTRUCT_HF_REVISION, use_fast=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest: dict[str, Any] = {"seed": SEED, "added": ADDED, "train": {}}
    for name, rows in training_splits(training, args.cache_dir).items():
        trained = training.sample_ids([str(row["example_id"]) for row in rows])
        added = choose(rows, trained, held_out)
        for row in rows:
            row["metadata"] = {**row.get("metadata", {}), "split": "train", "attuner_training": "true"}
        for label, ids in ((f"{name}-added", added), (f"{name}-16k", trained | added)):
            chosen = [row for row in rows if str(row["example_id"]) in ids]
            manifest["train"][label] = training.write_dataset(args.output_dir, f"train-{label}", chosen, tokenizer)
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
