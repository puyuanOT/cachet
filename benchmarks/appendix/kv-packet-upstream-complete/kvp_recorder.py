"""Run upstream KV Packet's run_eval.py unmodified and record each scored example.

Usage (inside the isolated upstream environment, from the upstream checkout root):

    python kvp_recorder.py --records out.jsonl --dataset hotpot_qa \
        [--example-start 500] -- <run_eval.py arguments...>

run_eval.py imports ``get_cache_comb_func`` from ``kv_packet.cache_comb`` when it
starts, so wrapping that attribute before executing the script lets the recorder
see every example's returned counts without changing upstream code. The wrapper
passes every argument through and returns upstream's result unchanged.

``--example-start`` evaluates one shard of a dataset. The config's num_samples
is the shard's end; the recorder also wraps ``get_ret_eval_generator`` so the
examples before the start are generated and dropped. Upstream's generators draw
from seeded random state as they go, so generating the earlier examples keeps
the shard identical to the same positions of an unsharded run. Record indices
count from the start of the dataset.

run_eval.py raises on an example without documents, which stops the whole
config, so the recorder skips such examples in every method and writes a
``skipped`` row for each.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import itertools
import json
import runpy
import sys
import time
from pathlib import Path


def _sha256_json(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--records", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--upstream-root", default=".")
    parser.add_argument("--example-start", type=int, default=0)
    parser.add_argument("run_eval_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    run_eval_args = [arg for arg in args.run_eval_args if arg != "--"]
    if args.example_start < 0:
        raise SystemExit("--example-start must be non-negative")

    upstream_root = Path(args.upstream_root).resolve()
    sys.path.insert(0, str(upstream_root))
    import kv_packet.cache_comb as cache_comb
    import kv_packet.dataset as dataset

    original_get_ret_eval_generator = dataset.get_ret_eval_generator
    records_path = Path(args.records)
    records_path.parent.mkdir(parents=True, exist_ok=True)
    records = records_path.open("a", encoding="utf-8")
    # run_eval evaluates entries in the order the generator yields them.
    yielded_indices: collections.deque[int] = collections.deque()
    skipped_indices: set[int] = set()

    def get_ret_eval_generator(**kwargs):
        if kwargs["num_samples"] <= args.example_start:
            raise SystemExit("num_samples must exceed --example-start")
        yielded_indices.clear()
        entries = itertools.islice(original_get_ret_eval_generator(**kwargs), args.example_start, None)

        def evaluable():
            for index, entry in enumerate(entries, start=args.example_start):
                # run_eval raises on an entry without documents, which would stop the whole config.
                if len(entry["documents"]) == 0:
                    if index not in skipped_indices:
                        skipped_indices.add(index)
                        records.write(json.dumps({"dataset": args.dataset, "index": index, "skipped": "no documents"}) + "\n")
                        records.flush()
                    continue
                yielded_indices.append(index)
                yield entry

        return evaluable()

    dataset.get_ret_eval_generator = get_ret_eval_generator
    original_get_cache_comb_func = cache_comb.get_cache_comb_func

    def get_cache_comb_func(method: str):
        func = original_get_cache_comb_func(method)

        def recorded(**kwargs):
            captured: dict[str, str] = {}
            postprocess = kwargs.get("answer_postprocess_func")
            if postprocess is not None:

                def recording_postprocess(pred_answer: str, gold_answer: str):
                    captured["raw_prediction"] = pred_answer
                    processed = postprocess(pred_answer, gold_answer)
                    captured["prediction"], captured["gold"] = processed
                    return processed

                kwargs["answer_postprocess_func"] = recording_postprocess
            started = time.perf_counter()
            result = func(**kwargs)
            elapsed = time.perf_counter() - started
            documents = list(kwargs["documents"])
            records.write(
                json.dumps(
                    {
                        "dataset": args.dataset,
                        "method": method,
                        "index": yielded_indices.popleft(),
                        "example_sha256": _sha256_json(
                            [kwargs["preamble"], documents, kwargs["task_prompt"], kwargs["answer"]]
                        ),
                        "num_documents": len(documents),
                        "tp": int(result["tp"]),
                        "fp": int(result["fp"]),
                        "fn": int(result["fn"]),
                        "ttft_s": float(result["ttft"]),
                        "flops": float(result["flops"]),
                        "elapsed_s": elapsed,
                        "raw_prediction": captured.get("raw_prediction"),
                        "prediction": captured.get("prediction"),
                        "gold": captured.get("gold", kwargs["answer"]),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            records.flush()
            return result

        return recorded

    cache_comb.get_cache_comb_func = get_cache_comb_func
    sys.argv = [str(upstream_root / "run_eval.py"), *run_eval_args]
    try:
        runpy.run_path(str(upstream_root / "run_eval.py"), run_name="__main__")
    finally:
        records.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
