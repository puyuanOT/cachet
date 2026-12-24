"""Score answers to the papers' prompts with the authors' own code, on CPU, keeping no text.

    python score_paper_answers.py kv-packet --upstream-root KVPACKET --prompts niah.jsonl --answers answers.jsonl --output scores.json
    python score_paper_answers.py infoflow-kv --upstream-root INFOFLOW_KV --prompts hotpotqa.jsonl --answers answers.jsonl --output scores.json
    python score_paper_answers.py attuner --upstream-root ATTUNER --prompts musique.jsonl --answers answers.jsonl --output scores.json
    python score_paper_answers.py gap --upstream-root INFOFLOW_KV --prompts long_context-musique.jsonl --answers answers.jsonl --output scores.json

``--prompts`` is ``paper_inputs.py``'s output, which carries each example's references, and
``--answers`` is ``serve_paper_prompts.py``'s. The output holds, per arm, example ids and F1;
KV Packet's also holds upstream's true-positive, false-positive, and false-negative counts.
``gap`` scores ``gap_inputs.py``'s prompts. The answer is taken out by the parser of the
question template it answers (InfoFlow KV's harness, or Quality v2's ``<final_answer>``
block), and every cell then uses one token F1 with the harness's normalization. An answer
that cannot be extracted scores 0.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

Score = Callable[[Mapping[str, Any], str], dict[str, Any]]


def count_f1(counts: Sequence[int]) -> float:
    """Per-example F1 from true positives, false positives, and false negatives."""

    true, extra, missed = counts
    return 2 * true / (2 * true + extra + missed) if true else 0.0


def kv_packet(root: Path, dataset: str) -> Score:
    sys.path.insert(0, str(root))
    from kv_packet.dataset import ANSWER_POSTPROCESS_DICT
    from kv_packet.utils.metric import f1_states

    postprocess = ANSWER_POSTPROCESS_DICT[dataset]

    def score(prompt: Mapping[str, Any], text: str) -> dict[str, Any]:
        predicted, gold = postprocess(text, prompt["source"]["answer"])
        counts = list(f1_states(gold_tokens=gold.split(), pred_tokens=predicted.split()))
        return {"f1": count_f1(counts), "counts": counts}

    return score


def infoflow_kv(root: Path, dataset: str) -> Score:
    sys.path.insert(0, str(root / "llm"))
    from benchmarks.longbench import LongBenchDataset

    benchmark = LongBenchDataset(dataset)
    # The harness strips a decoded answer before scoring it.
    return lambda prompt, text: {"f1": float(benchmark.compute_f1(prompt["source"], text.strip()))}


def token_f1(gold: Sequence[str], predicted: Sequence[str]) -> float:
    if not gold or not predicted:
        return float(gold == predicted)
    shared = sum((Counter(gold) & Counter(predicted)).values())
    return count_f1((shared, len(predicted) - shared, len(gold) - shared))


def gap(root: Path, dataset: str) -> Score:
    from document_kv_cache.quality_v2 import extract_first_final_answer

    sys.path.insert(0, str(root / "llm"))
    from benchmarks.longbench import LongBenchDataset

    benchmark = LongBenchDataset(dataset)

    def score(prompt: Mapping[str, Any], text: str) -> dict[str, Any]:
        source = prompt["source"]
        answer = extract_first_final_answer(text).extracted_answer if source["extract"] == "final_answer" else benchmark.parse_generation(text)
        predicted = benchmark.normalize_answer(answer).split()
        return {"f1": max(token_f1(benchmark.normalize_answer(reference).split(), predicted) for reference in source["references"]) if predicted else 0.0}

    return score


def attuner(root: Path, _dataset: str) -> Score:
    sys.path.insert(0, str(root / "src"))
    from attuner.evaluate import extract_answer

    evaluator = root / "third_party" / "musique"
    sys.path.insert(0, str(evaluator))
    spec = importlib.util.find_spec("metrics.answer")
    if spec is None:
        raise RuntimeError(f"{evaluator} does not hold MuSiQue's evaluator")
    from metrics.answer import AnswerMetric

    def score(prompt: Mapping[str, Any], text: str) -> dict[str, Any]:
        raw, metric = prompt["source"]["raw"], AnswerMetric()
        metric(extract_answer(text), [raw["answer"], *raw["answer_aliases"]])
        _exact_match, f1 = metric.get_metric()
        return {"f1": float(f1)}

    return score


SCORERS: dict[str, Callable[[Path, str], Score]] = {"kv-packet": kv_packet, "infoflow-kv": infoflow_kv, "attuner": attuner, "gap": gap}


def score_answers(prompts: Sequence[Mapping[str, Any]], answers: Sequence[Mapping[str, Any]], score: Score, *, arms: Sequence[str] | None = None) -> dict[str, dict[str, list[Any]]]:
    """Each arm's scores in prompt order. Every arm must answer the same prompts once."""

    by_id = {prompt["id"]: prompt for prompt in prompts}
    out: dict[str, dict[str, list[Any]]] = {}
    for arm in dict.fromkeys(answer["arm"] for answer in answers):
        if arms is not None and arm not in arms:
            continue
        texts = {answer["id"]: answer["text"] for answer in answers if answer["arm"] == arm}
        ids = [identifier for identifier in by_id if identifier in texts]
        if len(ids) != len(texts) or len(texts) != sum(answer["arm"] == arm for answer in answers):
            raise ValueError(f"{arm} answers a prompt twice or one that was not asked")
        scored = [score(by_id[identifier], texts[identifier]) for identifier in ids]
        out[arm] = {"ids": ids, **{key: [row[key] for row in scored] for key in scored[0]}}
    if len({tuple(cell["ids"]) for cell in out.values()}) > 1:
        raise ValueError("arms answered different prompts")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("method", choices=tuple(SCORERS))
    parser.add_argument("--upstream-root", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--answers", required=True, type=Path)
    parser.add_argument("--arms", help="comma-separated; score only these, so full prefill can be read before any method")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    prompts, answers = ([json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] for path in (args.prompts, args.answers))
    score = SCORERS[args.method](args.upstream_root, prompts[0]["dataset"])
    scores = score_answers(prompts, answers, score, arms=args.arms.split(",") if args.arms else None)
    args.output.write_text(json.dumps({"dataset": prompts[0]["dataset"], "arms": scores}, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{args.output}: {({arm: len(cell['ids']) for arm, cell in scores.items()})}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
