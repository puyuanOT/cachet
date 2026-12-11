"""Run upstream KV Packet's run_eval.py unmodified and record each scored example.

Usage (inside the isolated upstream environment, from the upstream checkout root):

    python kvp_recorder.py --records out.jsonl --dataset hotpot_qa -- \
        <run_eval.py arguments...>

run_eval.py imports ``get_cache_comb_func`` from ``kv_packet.cache_comb`` when it
starts, so wrapping that attribute before executing the script lets the recorder
see every example's returned counts without changing upstream code. The wrapper
passes every argument through and returns upstream's result unchanged.
"""

from __future__ import annotations

import argparse
import hashlib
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
    parser.add_argument("run_eval_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    run_eval_args = [arg for arg in args.run_eval_args if arg != "--"]

    upstream_root = Path(args.upstream_root).resolve()
    sys.path.insert(0, str(upstream_root))
    import kv_packet.cache_comb as cache_comb

    original_get_cache_comb_func = cache_comb.get_cache_comb_func
    records_path = Path(args.records)
    records_path.parent.mkdir(parents=True, exist_ok=True)
    records = records_path.open("a", encoding="utf-8")

    def get_cache_comb_func(method: str):
        func = original_get_cache_comb_func(method)
        counter = {"index": 0}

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
                        "index": counter["index"],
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
            counter["index"] += 1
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
