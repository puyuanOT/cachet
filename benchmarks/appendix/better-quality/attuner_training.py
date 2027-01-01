"""Train an Attuner adapter on documents at local or true positions, or write its teacher answers with vLLM.

    attuner_training.py train --harness attuner_cachet.py --positions local --model-dir DIR --data-dir DIR \
        --dataset train-hotpotqa --teachers a.jsonl [--teachers b.jsonl] --output DIR
    attuner_training.py teachers --harness attuner_cachet.py --model-dir DIR --data-dir DIR --dataset train-hotpotqa-added --output rows.jsonl

``attuner_cachet.py`` is the pinned trainer of the Quality v2 canary, used unchanged: the same
recipe, loss, order, and seed. At true positions this trains exactly what it trains. At local
positions, the paper's method, one thing differs: every document is encoded from position 0, so the
reader sees each document's keys at positions counted from its own start. The rest of the prompt
keeps its true positions, as Cachet serves such an adapter.

``train`` runs in the trainer's environment (torch 2.8.0, transformers 4.57.1). ``teachers`` runs in
the vLLM serving environment: greedy full prefill, up to the harness's 256 tokens.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

POSITIONS = {"local": "segment_start", "true": "true_positions"}
MAX_MODEL_LEN = 8704


def load_harness(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("attuner_cachet", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def encode_documents_locally(harness: Any) -> None:
    """Make the harness encode each segment at positions counted from the segment's own start."""

    def local_cache(model: Any, example: Any, modules: Any) -> Any:
        parts, start = [], 0
        with harness.torch.no_grad(), harness.adapter(modules, False):
            for end in example.segment_ends:
                _, cache = harness.forward_tokens(model, example.prompt[start:end], position_start=0)
                parts.append(tuple((key.detach(), value.detach()) for key, value in cache))
                start = end
        return harness.concat_caches(parts)

    harness.vanilla_cache = local_cache


def teacher_answers(harness: Any, paths: Sequence[Path], examples: Sequence[Any]) -> dict[str, list[int]]:
    answers = {row["example_id"]: row["response_token_ids"] for path in paths for row in harness.read_jsonl(path)}
    missing = sum(example.example_id not in answers for example in examples)
    if missing:
        raise SystemExit(f"{missing} training examples have no teacher answer")
    return answers


def train(harness: Any, args: argparse.Namespace) -> None:
    if args.positions == "local":
        encode_documents_locally(harness)
    model, _ = harness.load_model(args.model_dir, args.device)
    examples = harness.load_examples(args.data_dir / f"{args.dataset}.tokens.npz", args.data_dir / f"{args.dataset}.ids.json")
    teachers = teacher_answers(harness, args.teachers, examples)
    config = {
        "rank": harness.RANK, "alpha": harness.ALPHA, "layers": list(harness.LAYERS), "target": "q_proj", "learning_rate": harness.LEARNING_RATE,
        "weight_decay": harness.WEIGHT_DECAY, "global_batch": harness.GLOBAL_BATCH, "epochs": harness.EPOCHS, "seed": harness.SEED,
        "max_grad_norm": harness.MAX_GRAD_NORM, "datasets": [args.dataset], "examples": len(examples), "geometry": POSITIONS[args.positions],
        "objective": "forward KL(full || attuner) over greedy full-prefill responses",
    }
    args.output.mkdir(parents=True, exist_ok=True)
    digest = harness.train(model, examples, teachers, args.output, config, lambda row: harness.append_jsonl(args.output / "train_log.jsonl", row))
    print(json.dumps({"adapter_sha256": digest}))


def teachers(harness: Any, args: argparse.Namespace) -> None:
    from vllm import LLM, SamplingParams

    examples = harness.load_examples(args.data_dir / f"{args.dataset}.tokens.npz", args.data_dir / f"{args.dataset}.ids.json")
    if any(len(example.prompt) + harness.MAX_NEW_TOKENS > MAX_MODEL_LEN for example in examples):
        raise SystemExit(f"a prompt leaves no room for a whole answer in {MAX_MODEL_LEN} tokens")
    llm = LLM(model=str(args.model_dir), dtype="bfloat16", max_model_len=MAX_MODEL_LEN, gpu_memory_utilization=0.9, enable_prefix_caching=False)
    outputs = llm.generate([{"prompt_token_ids": example.prompt} for example in examples], SamplingParams(temperature=0, max_tokens=harness.MAX_NEW_TOKENS))
    with args.output.open("w", encoding="utf-8") as handle:
        for example, output in zip(examples, outputs, strict=True):
            answer = output.outputs[0]
            tokens = list(answer.token_ids)
            if not tokens or answer.finish_reason not in ("stop", "length"):
                raise SystemExit(f"{example.example_id}: vLLM returned no complete answer")
            handle.write(json.dumps({"example_id": example.example_id, "response_token_ids": tokens, "finish_reason": answer.finish_reason, "output_tokens": len(tokens)}) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("train", "teachers"))
    parser.add_argument("--harness", required=True, type=Path)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--data-dir", required=True, type=Path)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--positions", choices=sorted(POSITIONS))
    parser.add_argument("--teachers", action="append", default=[], type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if (args.command == "train") != bool(args.positions and args.teachers):
        parser.error("train, and only train, needs --positions and --teachers")
    {"train": train, "teachers": teachers}[args.command](load_harness(args.harness), args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
