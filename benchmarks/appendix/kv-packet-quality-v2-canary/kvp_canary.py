"""Paired Transformers-only Quality v2 canary: full prefill, Vanilla KV, and KV Packet.

For each example the harness builds Cachet's Quality v2 prompt and runs four arms
through one greedy decode loop:

- ``baseline_prefill``: the whole logical prompt in one forward pass.
- ``vanilla_prefill``: Cachet's per-document segments (the instructions and the
  "Documents:" header ride on the first), each computed alone; keys stored before
  RoPE are rotated to the segment's absolute offset. The question runs live.
- ``kv_packet``: the instructions and header as their own segment, then each
  document segment wrapped in the dataset's upstream adapter. Adapter slots take
  positions, so the question starts after the last trailer.
- ``kv_packet_without_adapters``: ``kv_packet``'s segmentation with no adapter.

An example is skipped in every arm when either segmentation's independently
tokenized pieces do not compose to the logical prompt's leading tokens. With
``--fidelity-documents`` the harness first compares Cachet's wrapped KV with
upstream's ``wrap`` + ``get_kv_caches`` on the same document pieces.

Writes one JSON line per example and arm to ``--records``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from itertools import chain
from pathlib import Path
from typing import Any

import torch
from document_kv_cache._benchmark_datasets import load_benchmark_jsonl
from document_kv_cache.benchmarks import (
    DatasetScoreContext,
    benchmark_cache_prefix_segments,
)
from document_kv_cache.kv_packet import (
    DocumentKV,
    compute_document_kv,
    load_kv_packet_adapter,
)
from document_kv_cache.quality_v2 import (
    quality_v2_primary_metric,
    quality_v2_scorer_registry,
)
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ARMS = ("baseline_prefill", "vanilla_prefill", "kv_packet", "kv_packet_without_adapters")
DOCUMENTS_HEADER = "Documents:\n\n"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def build_plan(example: Any, tokenizer: Any, scorer: Any) -> dict[str, Any]:
    """Token pieces for every arm, and whether both segmentations compose exactly."""

    def tokenize(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    prompt = scorer.prompt_parts(example).prefill_prompt
    full = tokenize(prompt)
    segments = [text for _chunk_id, text in benchmark_cache_prefix_segments(example, scorer=scorer)]
    first = segments[0]
    split = first.find(DOCUMENTS_HEADER)
    if split < 0:
        raise ValueError("cache prefix does not contain the Documents header")
    split += len(DOCUMENTS_HEADER)
    packet_texts = [first[:split], first[split:], *segments[1:]]
    vanilla_pieces = [tokenize(text) for text in segments]
    packet_pieces = [tokenize(text) for text in packet_texts]
    prefix_tokens = sum(len(piece) for piece in vanilla_pieces)
    aligned = (
        list(chain.from_iterable(vanilla_pieces)) == full[:prefix_tokens]
        and list(chain.from_iterable(packet_pieces)) == full[:prefix_tokens]
        and all(packet_pieces)
        and prefix_tokens < len(full)
    )
    return {
        "prompt": prompt,
        "full": full,
        "vanilla_pieces": vanilla_pieces,
        "preamble": packet_pieces[0],
        "documents": packet_pieces[1:],
        "prefix_tokens": prefix_tokens,
        "aligned": aligned,
    }


class Harness:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.device = torch.device(args.device)
        self.model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_path)
        eos = self.model.generation_config.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        self.adapter = load_kv_packet_adapter(args.adapter, expected_sha256=args.adapter_sha256)
        self.scorer = quality_v2_scorer_registry().get(args.dataset)
        self.primary_metric = quality_v2_primary_metric(args.dataset)

    def ids(self, token_ids: list[int]) -> torch.Tensor:
        return torch.tensor(token_ids, dtype=torch.long, device=self.device)

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def plan(self, example: Any) -> dict[str, Any]:
        return build_plan(example, self.tokenizer, self.scorer)

    def assemble(self, pieces: list[DocumentKV]) -> tuple[DynamicCache, int]:
        offset = 0
        keys: list[list[torch.Tensor]] = []
        values: list[list[torch.Tensor]] = []
        for kv in pieces:
            rotated = kv.keys_at(offset)
            if not keys:
                keys = [[] for _ in rotated]
                values = [[] for _ in rotated]
            for layer, key in enumerate(rotated):
                keys[layer].append(key)
                values[layer].append(kv.values[layer])
            offset += kv.slot_count
        data = [
            (torch.cat(layer_keys, dim=1).unsqueeze(0), torch.cat(layer_values, dim=1).unsqueeze(0))
            for layer_keys, layer_values in zip(keys, values)
        ]
        return DynamicCache(ddp_cache_data=data, config=self.model.config), offset

    def decode(self, cache: DynamicCache, input_ids: list[int], start: int) -> dict[str, Any]:
        self.sync()
        started = time.perf_counter()
        with torch.no_grad():
            positions = torch.arange(start, start + len(input_ids), device=self.device).unsqueeze(0)
            out = self.model(
                input_ids=self.ids(input_ids).unsqueeze(0),
                position_ids=positions,
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            token = int(out.logits[0, -1].argmax())
            self.sync()
            ttft = time.perf_counter() - started
            generated = [token]
            position = start + len(input_ids)
            while token not in self.eos_ids and len(generated) < self.args.max_new_tokens:
                out = self.model(
                    input_ids=torch.tensor([[token]], device=self.device),
                    position_ids=torch.tensor([[position]], device=self.device),
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                token = int(out.logits[0, -1].argmax())
                generated.append(token)
                position += 1
        self.sync()
        text_ids = [t for t in generated if t not in self.eos_ids]
        return {
            "output_text": self.tokenizer.decode(text_ids, skip_special_tokens=True),
            "completion_tokens": len(generated),
            "stopped": "eos" if generated[-1] in self.eos_ids else "cap",
            "ttft_s": ttft,
            "decode_s": time.perf_counter() - started,
        }

    def run_arm(self, arm: str, plan: dict[str, Any]) -> dict[str, Any]:
        full = plan["full"]
        prefix = plan["prefix_tokens"]
        self.sync()
        started = time.perf_counter()
        if arm == "baseline_prefill":
            cache, length, suffix, slots = DynamicCache(config=self.model.config), 0, full, 0
        else:
            if arm == "vanilla_prefill":
                pieces = [compute_document_kv(self.model, self.ids(p)) for p in plan["vanilla_pieces"]]
            else:
                adapter = self.adapter if arm == "kv_packet" else None
                pieces = [compute_document_kv(self.model, self.ids(plan["preamble"]))]
                pieces += [compute_document_kv(self.model, self.ids(p), adapter=adapter) for p in plan["documents"]]
            self.sync()
            offline = time.perf_counter() - started
            cache, length = self.assemble(pieces)
            del pieces
            suffix, slots = full[prefix:], length
        offline_s = 0.0 if arm == "baseline_prefill" else offline
        result = self.decode(cache, suffix, length)
        del cache
        return {**result, "offline_s": offline_s, "cache_slots": slots, "live_tokens": len(suffix)}

    def score(self, example: Any, output_text: str) -> dict[str, Any]:
        extraction, scores = self.scorer.score_output(
            DatasetScoreContext(
                dataset=example.dataset,
                example_id=example.example_id,
                output_text=output_text,
                references=example.references,
                metadata=example.metadata,
            )
        )
        return {
            "metrics": {name: float(value) for name, value in scores.items()},
            "primary": float(scores[self.primary_metric]),
            "parser_status": None if extraction is None else extraction.status,
            "extracted_answer": None if extraction is None else extraction.extracted_answer,
        }

    def fidelity(self, plans: list[dict[str, Any]]) -> dict[str, Any]:
        sys.path.insert(0, self.args.upstream_root)
        from kv_packet.cache import get_kv_caches
        from kv_packet.packet_wrapper import load_wrapper

        wrapper = load_wrapper(self.args.adapter, device=self.device)
        checks = []
        documents = [doc for plan in plans if plan["aligned"] for doc in plan["documents"]]
        for doc in documents[: self.args.fidelity_documents]:
            ids = self.ids(doc).unsqueeze(0)
            with torch.no_grad():
                wrapped = wrapper.wrap(self.model.get_input_embeddings()(ids)[0]).unsqueeze(0)
            upstream = get_kv_caches(self.model, input_embeds=wrapped)[0]
            rerun = get_kv_caches(self.model, input_embeds=wrapped)[0]
            kv = compute_document_kv(self.model, ids, adapter=self.adapter)
            keys = kv.keys_at(0)
            worst_key = worst_value = noise = 0.0
            for layer, key in enumerate(keys):
                up_key = upstream[layer].key[0].float()
                scale = max(up_key.abs().max().item(), 1.0)
                worst_key = max(worst_key, (key.float() - up_key).abs().max().item() / scale)
                worst_value = max(worst_value, (kv.values[layer].float() - upstream[layer].value[0].float()).abs().max().item())
                noise = max(noise, (rerun[layer].value[0].float() - upstream[layer].value[0].float()).abs().max().item())
            checks.append(
                {
                    "tokens": len(doc),
                    "slots": kv.slot_count,
                    "max_key_error_over_scale": worst_key,
                    "max_value_error": worst_value,
                    "upstream_rerun_max_value_error": noise,
                }
            )
        return {
            "documents": len(checks),
            "adapter_matches_upstream": all(
                torch.equal(ours.to(theirs.dtype), theirs[0].detach().cpu())
                for ours, theirs in ((self.adapter.header, wrapper.header), (self.adapter.trailer, wrapper.trailer))
            ),
            "max_key_error_over_scale": max(c["max_key_error_over_scale"] for c in checks),
            "max_value_error": max(c["max_value_error"] for c in checks),
            "upstream_rerun_max_value_error": max(c["upstream_rerun_max_value_error"] for c in checks),
            "checks": checks,
        }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=("biography", "hotpotqa", "musique", "niah"))
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-sha256", required=True)
    parser.add_argument("--records", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--fidelity-documents", type=int, default=0)
    parser.add_argument("--fidelity-json")
    parser.add_argument("--upstream-root")
    args = parser.parse_args()
    arms = [arm for arm in args.arms.split(",") if arm]
    if any(arm not in ARMS for arm in arms):
        raise SystemExit(f"--arms must name arms from {ARMS}")

    harness = Harness(args)
    examples = load_benchmark_jsonl(args.input_jsonl, dataset=args.dataset, limit=args.limit, require_dataset=True)
    plans = [harness.plan(example) for example in examples]
    if args.fidelity_documents:
        Path(args.fidelity_json).write_text(json.dumps(harness.fidelity(plans), indent=1))
    records = Path(args.records)
    records.parent.mkdir(parents=True, exist_ok=True)
    with records.open("w", encoding="utf-8") as handle:
        for index, (example, plan) in enumerate(zip(examples, plans)):
            base = {
                "dataset": args.dataset,
                "index": index,
                "example_id": example.example_id,
                "example_sha256": sha256_text(plan["prompt"]),
                "documents": len(plan["documents"]),
                "prompt_tokens": len(plan["full"]),
                "prefix_tokens": plan["prefix_tokens"],
                "aligned": plan["aligned"],
            }
            if not plan["aligned"]:
                handle.write(json.dumps({**base, "arm": None, "skipped": "segment_alignment"}) + "\n")
                handle.flush()
                continue
            for arm in arms:
                result = harness.run_arm(arm, plan)
                scored = harness.score(example, result["output_text"])
                handle.write(json.dumps({**base, "arm": arm, **result, **scored}, ensure_ascii=False) + "\n")
                handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
