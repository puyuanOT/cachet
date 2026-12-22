"""Run the InfoFlow KV authors' code on the canary's own prompts, split where Cachet splits them.

Runs in the upstream reproduction's environment, from its patched copy of the code at
725b75c (``qwen3_4b_instruct.patch``), without the sink token. The inputs hold token ids
that ``prepare_upstream_inputs.py`` wrote: each cached segment, cut at the last whole
16-token block as Cachet's connector does, the rest of the prompt, and the question. The
authors' extractor, scorer, recomputer, and greedy generation then run unchanged. Writes
the selected positions and the answer's text, which stay off the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ["INFOFLOW_NO_SINK"] = "1"

SCORING_LAYERS = [22, 23, 24, 25]
RATIO = 0.15


class SegmentTokenizer:
    """Hands the extractor each segment's token ids under a placeholder name; everything else is the real tokenizer."""

    def __init__(self, tokenizer) -> None:
        self._tokenizer, self.segments = tokenizer, {}

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)

    def __call__(self, texts, **_options):
        import torch

        if not isinstance(texts, list) or len(texts) != 1:
            raise ValueError("the reference extracts one segment at a time")
        ids = torch.tensor([self.segments[texts[0]]])
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upstream-llm-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--inputs", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    sys.path[:0] = [args.upstream_llm_dir, str(Path(args.upstream_llm_dir) / "scripts")]
    import torch
    from models.qwen.kv_cache import ImportanceScorer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import inference_with_recompute_kv as driver

    device = torch.device("cuda")
    tokenizer = SegmentTokenizer(AutoTokenizer.from_pretrained(args.model_dir))
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(device).eval()
    parts = driver.get_model_components("qwen3-4b-instruct", device, model, tokenizer)
    config = model.config
    scorer = ImportanceScorer(model, method="norm", layer_indices=SCORING_LAYERS, num_heads=config.num_attention_heads, num_kv_heads=config.num_key_value_heads)
    rows = []
    for line in Path(args.inputs).read_text(encoding="utf-8").splitlines():
        example = json.loads(line)
        names = [f"segment-{index}" for index in range(len(example["segments"]))]
        tokenizer.segments = dict(zip(names, example["segments"], strict=True))
        # The extractor splits on blank lines, so this yields exactly the named segments.
        cached = parts["extractor"].extract_with_rope_correction("\n\n".join(names), default_split=True, batch_size=1)
        if list(cached.chunk_lens) != [len(segment) for segment in example["segments"]]:
            raise ValueError(f"{example['example_id']}: the extractor split the prompt differently")
        scores = scorer.compute(kv_data=cached, query_input_ids=torch.tensor([example["question"]], device=device))
        positions = scorer.select_positions(scores, ratio=RATIO, exclude_first_tokens=cached.chunk_lens[0])
        updated = parts["recomputer"].recompute(cached, positions)
        answer = parts["inference"].generate(updated, torch.tensor([example["rest"]], device=device), max_new_tokens=256)
        rows.append(
            {
                "dataset": example["dataset"], "example_id": example["example_id"], "context_tokens": sum(cached.chunk_lens),
                "positions": sorted(int(position) for position in positions), "text": answer["text"], "tokens_generated": answer["tokens_generated"],
            }
        )
        print(example["example_id"], len(rows[-1]["positions"]), flush=True)
        del cached, updated
        torch.cuda.empty_cache()
    Path(args.output).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
