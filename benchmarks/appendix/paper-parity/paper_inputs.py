"""Write each paper's prompts as token ids, built by the authors' own code, for ``serve_paper_prompts.py``.

    python paper_inputs.py kv-packet --upstream-root KVPACKET --tokenizer-dir MODEL --dataset niah --end 500 --output niah.jsonl
    python paper_inputs.py infoflow-kv --upstream-root INFOFLOW_KV --tokenizer-dir MODEL --input-jsonl hotpotqa.jsonl --dataset hotpotqa --output hotpotqa.jsonl
    python paper_inputs.py attuner --upstream-root ATTUNER --tokenizer-dir MODEL --input-jsonl prepared/musique/test.jsonl --output musique.jsonl

Runs on CPU in the matching reproduction's environment, because it imports the authors'
loaders, templates, and splitting. A row holds:

- ``full``: the prompt of the authors' full-prefill arm;
- ``segments``: the token ids each cached segment holds, in order. In KV Packet's a wrapped
  document's adapter slots are the placeholder token;
- ``rest``: what follows the segments in the authors' reuse arm, which can differ from
  ``full``'s text by a separator;
- ``question``: the ids InfoFlow KV scores with, otherwise empty;
- ``max_tokens``, and ``source``, which scoring needs. Rows stay off the repository.

Cachet caches a contiguous prefix. Where the authors compute text between documents fresh,
as Attuner's code does, that text joins the document after it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Callable, Iterator, Sequence
from itertools import islice
from pathlib import Path
from typing import Any

PLACEHOLDER = "<|fim_pad|>"
ADAPTER_SLOTS = 8
INFOFLOW_MAX_TOKENS = 32
ATTUNER_MAX_TOKENS = 512

Tokenize = Callable[[str], list[int]]


def input_sha256(preamble: str, documents: Sequence[str], task_prompt: str, answer: str) -> str:
    """The digest KV Packet's recorder stored for the same example."""

    text = json.dumps([preamble, list(documents), task_prompt, answer], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def kv_packet_row(entry: dict[str, Any], tokenize: Tokenize, placeholder: int) -> dict[str, Any]:
    preamble, documents, task_prompt = entry["preamble"], list(entry["documents"]), entry["task_prompt"]
    slots = [placeholder] * ADAPTER_SLOTS
    return {
        "full": tokenize(" ".join([preamble, *documents] if preamble else documents) + " " + task_prompt),
        "segments": [*([tokenize(preamble)] if preamble else []), *(slots + tokenize(document) + slots for document in documents)],
        "rest": tokenize(task_prompt),
        "question": [],
        "source": {"answer": entry["answer"], "example_sha256": input_sha256(preamble, documents, task_prompt, entry["answer"])},
    }


def infoflow_row(sample: dict[str, Any], tokenize: Tokenize, split: Callable[[str], list[str]], driver: Any) -> dict[str, Any]:
    context, query = sample["context"], sample["input"]
    return {
        "full": tokenize(driver.build_full_prompt(context, query, "qwen", None)),
        "segments": [tokenize(passage) for passage in split(driver.get_chat_prefix("qwen") + context)],
        "rest": tokenize(driver.build_query_prompt(query, "qwen") + driver.get_chat_suffix("qwen")),
        "question": tokenize(query),
        "source": {"answers": sample["answers"], "input": query},
    }


def attuner_row(token_ids: Sequence[int], spans: Sequence[tuple[int, int]]) -> dict[str, Any]:
    """Cut the authors' planned prompt after each document; text before a document joins it."""

    ends = [end for _, end in spans]
    starts = [0, *ends[:-1]]
    return {
        "full": list(token_ids),
        "segments": [list(token_ids[start:end]) for start, end in zip(starts, ends, strict=True)],
        "rest": list(token_ids[ends[-1] :]),
        "question": [],
    }


def kv_packet(args: argparse.Namespace, tokenizer: Any, tokenize: Tokenize) -> Iterator[dict[str, Any]]:
    from kv_packet.dataset import get_ret_eval_generator

    root = Path(args.upstream_root) / "eval_config" / "qwen_3_4b" / args.dataset
    config = json.loads((root / "_default.json").read_text(encoding="utf-8"))
    data = config["dataset"]
    entries = get_ret_eval_generator(
        name=data["dataset_name"], num_samples=args.end, num_data_strs=data["num_data_strs"], num_shots=data["num_shots"], subset=data["subset"],
        split=data["split"], seed=data["seed"], tokenizer=tokenizer, data_kwargs=dict(data.get("data_kwargs", {})),
    )
    (placeholder,) = tokenize(PLACEHOLDER)
    for index, entry in enumerate(entries):
        if entry["documents"]:
            yield {"id": str(index), **kv_packet_row(entry, tokenize, placeholder), "max_tokens": config["model"]["generation_kwargs"]["max_new_tokens"]}


def infoflow_kv(args: argparse.Namespace, _tokenizer: Any, tokenize: Tokenize) -> Iterator[dict[str, Any]]:
    sys.path.insert(0, str(Path(args.upstream_root) / "llm" / "scripts"))
    import inference_with_recompute_kv as driver
    from models.qwen.kv_cache.extractor import KVCacheExtractor

    split = KVCacheExtractor._default_split
    extractor = KVCacheExtractor.__new__(KVCacheExtractor)
    lines = Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()
    # The harness runs the first example as its warm-up and does not score it.
    for line in islice(lines, 1, args.end):
        sample = json.loads(line)
        yield {"id": sample["_id"], **infoflow_row(sample, tokenize, lambda text: split(extractor, text), driver), "max_tokens": INFOFLOW_MAX_TOKENS}


def attuner(args: argparse.Namespace, tokenizer: Any, _tokenize: Tokenize) -> Iterator[dict[str, Any]]:
    from attuner.plan import build_plan

    for line in islice(Path(args.input_jsonl).read_text(encoding="utf-8").splitlines(), args.end):
        example = json.loads(line)
        plan = build_plan(tokenizer, example, enable_thinking=False)
        row = attuner_row(plan.token_ids, [(segment.start, segment.end) for segment in plan.segments])
        yield {"id": example["instance_id"], **row, "max_tokens": ATTUNER_MAX_TOKENS, "source": {"raw": example["raw"]}}


BUILDERS = {"kv-packet": (kv_packet, ""), "infoflow-kv": (infoflow_kv, "llm"), "attuner": (attuner, "src")}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=tuple(BUILDERS))
    parser.add_argument("--upstream-root", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--dataset", default="musique")
    parser.add_argument("--input-jsonl", help="the paper's examples, for InfoFlow KV and Attuner")
    parser.add_argument("--end", type=int, help="stop before this position of the paper's order")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    build, package = BUILDERS[args.method]
    sys.path.insert(0, str(Path(args.upstream_root) / package))

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    rows = build(args, tokenizer, lambda text: list(tokenizer(text, add_special_tokens=False).input_ids))
    count = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps({"method": args.method, "dataset": args.dataset, **row}, ensure_ascii=False, separators=(",", ":")) + "\n")
            count += 1
    print(f"{args.output}: {count} prompts, SHA-256 {hashlib.sha256(args.output.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
