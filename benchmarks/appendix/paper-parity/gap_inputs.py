"""Write the prompts of the one-factor tests of InfoFlow KV's gap, for ``serve_paper_prompts.py``.

    python gap_inputs.py --dataset hotpotqa --authors-prompts if-hotpotqa.jsonl --our-examples prepared/hotpotqa-*.jsonl \
        --tokenizer-dir QWEN3_4B_INSTRUCT --output-dir gap

``--authors-prompts`` is ``paper_inputs.py``'s InfoFlow KV output, and ``--our-examples`` are
Quality v2's prepared examples. The authors' questions are matched to ours by their text.
Each cell in ``campaign-plan.json`` changes one thing about one setup's prompts:

- ``prompt_on_authors_documents``: Quality v2's question template after the authors' documents;
- ``prompt_on_our_documents``: the authors' question template after our documents;
- ``short_documents``: the authors' documents, each cut to its first 250 tokens;
- ``long_context``: our documents among unrelated paragraphs of the same dataset;
- ``more_tokens_recomputed``: our prompts unchanged; the harness recomputes more tokens.

A question template is everything after the last document, with its answer budget. What comes
before the documents, and how they are split, stays with the documents.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import random
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import benchmark_cache_prefix_segments, build_prefill_prompt
from document_kv_cache.quality_v2 import quality_v2_scorer_registry

PLAN = json.loads((Path(__file__).resolve().parent / "campaign-plan.json").read_text(encoding="utf-8"))
SEED = PLAN["bootstrap"]["seed"]
SHORT_DOCUMENT_TOKENS = 250
LONG_CONTEXT_TOKENS = 15_000
AUTHORS_MAX_TOKENS, OUR_MAX_TOKENS = 32, 256

Tokenize = Callable[[str], list[int]]


def normalized(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def references(ours: Any, authors: Mapping[str, Any]) -> list[str]:
    """Every accepted answer of either setup, so a cell's score does not depend on whose list it uses."""

    return list(dict.fromkeys([*ours.references, *([ours.expected_answer] if ours.expected_answer else []), *authors["source"]["answers"]]))


def our_parts(example: Any, scorer: Any, tokenize: Tokenize) -> tuple[list[list[int]], list[int]]:
    """Quality v2's cached segments and question template, as the token ids Cachet serves."""

    prompt = tokenize(build_prefill_prompt(example, scorer=scorer))
    segments = [tokenize(text) for _, text in benchmark_cache_prefix_segments(example, scorer=scorer)]
    stored = [token for segment in segments for token in segment]
    if prompt[: len(stored)] != stored:
        raise ValueError(f"{example.example_id}: the segments' tokens are not the prompt's prefix")
    return segments, prompt[len(stored) :]


def row(segments: Sequence[Sequence[int]], rest: Sequence[int], *, full: Sequence[int], question: Sequence[int], ours: bool, accepted: Sequence[str]) -> dict[str, Any]:
    return {
        "full": list(full), "segments": [list(segment) for segment in segments], "rest": list(rest), "question": list(question),
        "max_tokens": OUR_MAX_TOKENS if ours else AUTHORS_MAX_TOKENS, "source": {"references": list(accepted), "extract": "final_answer" if ours else "longbench"},
    }


def with_unrelated_documents(example: Any, pool: Sequence[Any], accepted: Sequence[str], measure: Callable[[Any], int]) -> Any:
    """The example's documents, in order, at random places among others that share no title and hold no accepted answer."""

    rng = random.Random(f"{SEED}:{example.dataset}:{example.example_id}")
    titles = {normalized(str(document.metadata.get("title", document.document_id))) for document in example.documents}
    answers = [f" {normalized(answer)} " for answer in accepted if len(normalized(answer)) > 2]
    chosen, total = [], sum(measure(document) for document in example.documents)
    for index in rng.sample(range(len(pool)), len(pool)):
        document = pool[index]
        title = normalized(str(document.metadata.get("title", document.document_id)))
        text = f" {normalized(' '.join(chunk.text for chunk in document.chunks))} "
        if title in titles or any(answer in text for answer in answers):
            continue
        size = measure(document)
        if total + size > LONG_CONTEXT_TOKENS:
            break
        titles.add(title)
        chosen.append(document)
        total += size
    places = sorted(rng.sample(range(len(chosen) + len(example.documents)), len(example.documents)))
    merged, own, other = [], iter(example.documents), iter(chosen)
    for position in range(len(chosen) + len(example.documents)):
        document = next(own) if position in places else next(other)
        # MuSiQue names documents by their place in the prompt.
        merged.append(dataclasses.replace(document, document_id=str(position)) if example.dataset == "musique" else document)
    return dataclasses.replace(example, documents=tuple(merged))


def build_cells(authors: Sequence[Mapping[str, Any]], examples: Sequence[Any], tokenize: Tokenize, decode: Callable[[Sequence[int]], str], scorer: Any) -> dict[str, list[dict[str, Any]]]:
    by_query = {normalized(example.query): example for example in examples}
    pool = [document for example in examples for document in example.documents]
    sizes: dict[int, int] = {}

    def measure(document: Any) -> int:
        if id(document) not in sizes:
            # The first of two copies carries the prompt's opening; the second is the document as served.
            twice = dataclasses.replace(examples[0], documents=(document, document))
            sizes[id(document)] = len(tokenize(benchmark_cache_prefix_segments(twice, scorer=scorer)[1][1]))
        return sizes[id(document)]

    cells: dict[str, list[dict[str, Any]]] = {name: [] for name, cell in PLAN["gap"]["cells"].items() if "against" in cell}
    for theirs in authors:
        example = by_query[normalized(theirs["source"]["input"])]
        accepted, identity = references(example, theirs), {"id": theirs["id"], "our_id": example.example_id}
        segments, template = our_parts(example, scorer, tokenize)
        stored = [token for segment in segments for token in segment]
        question, their_template = tokenize(example.query), list(theirs["rest"])
        if theirs["full"][-len(their_template) :] != their_template:
            raise ValueError(f"{theirs['id']}: the authors' full prompt does not end with their question template")
        before = theirs["full"][: -len(their_template)]
        cells["prompt_on_authors_documents"].append({**identity, **row(theirs["segments"], template, full=[*before, *template], question=theirs["question"], ours=True, accepted=accepted)})
        cells["prompt_on_our_documents"].append({**identity, **row(segments, their_template, full=[*stored, *their_template], question=question, ours=False, accepted=accepted)})
        prefix, *documents = theirs["segments"]
        short = [document[:SHORT_DOCUMENT_TOKENS] for document in documents]
        text = "\n".join([decode(prefix), *(decode(document) for document in short), decode(their_template)])
        cells["short_documents"].append({**identity, **row([prefix, *short], their_template, full=tokenize(text), question=theirs["question"], ours=False, accepted=accepted)})
        long_segments, long_template = our_parts(with_unrelated_documents(example, pool, accepted, measure), scorer, tokenize)
        cells["long_context"].append({**identity, **row(long_segments, long_template, full=[*(token for segment in long_segments for token in segment), *long_template], question=question, ours=True, accepted=accepted)})
        cells["more_tokens_recomputed"].append({**identity, **row(segments, template, full=[*stored, *template], question=question, ours=True, accepted=accepted)})
    return cells


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True, choices=tuple(PLAN["gap"]["questions"]))
    parser.add_argument("--authors-prompts", required=True, type=Path)
    parser.add_argument("--our-examples", required=True, nargs="+")
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_dir)
    authors = [json.loads(line) for line in args.authors_prompts.read_text(encoding="utf-8").splitlines()]
    examples = [example for path in sorted(args.our_examples) for example in load_benchmark_jsonl(path, dataset=args.dataset)]
    cells = build_cells(
        authors, examples, lambda text: list(tokenizer(text, add_special_tokens=False).input_ids), tokenizer.decode, quality_v2_scorer_registry().get(args.dataset),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in cells.items():
        path = args.output_dir / f"{name}-{args.dataset}.jsonl"
        path.write_text("".join(json.dumps({"method": "gap", "dataset": args.dataset, "cell": name, **value}, ensure_ascii=False, separators=(",", ":")) + "\n" for value in rows), encoding="utf-8")
        cached = sorted(sum(map(len, value["segments"])) for value in rows)
        documents = sorted(len(value["segments"]) for value in rows)
        print(f"{path.name}: {len(rows)} prompts, median {cached[len(cached) // 2]} cached tokens in {documents[len(documents) // 2]} segments, longest {cached[-1]}, SHA-256 {hashlib.sha256(path.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
