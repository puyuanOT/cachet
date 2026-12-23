"""Compare Cachet's selective recomputation in vLLM with vLLM computing every token over the same fused cache.

For each example, vLLM first serves the request through Cachet's connector, and the
script copies the request's KV before and after the recomputation. vLLM then serves the
same prompt with no handoff, so it computes every token itself. vLLM 0.30.0 writes each
layer's KV before the connector's ``wait_for_layer_load`` hook and runs attention after
it, so the hook replaces every *unselected* context token's KV with Vanilla KV's. The
selected tokens' KV is then vLLM's own answer to what Cachet computed.

Runs in the vLLM serving environment, in one process, on handoffs that
``cachet-benchmark-handoff-bundles`` wrote. Writes one JSON row per example.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

import torch  # noqa: E402

from document_kv_cache.benchmark_handoffs import read_benchmark_handoff_manifest_json  # noqa: E402
from document_kv_cache.benchmark_runner import load_benchmark_jsonl  # noqa: E402
from document_kv_cache.benchmarks import build_prefill_prompt  # noqa: E402
from document_kv_cache.quality_v2 import quality_v2_scorer_registry  # noqa: E402
from vllm_kv_injection.paged_kv_copy import slot_mapping_from_blocks  # noqa: E402
from vllm_kv_injection.selective_recompute import TritonCachedKV, select_highest  # noqa: E402

BLOCK_SIZE = 16
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"


class Probe:
    """Copies a request's KV around the recomputation, and turns full prefill into the overwrite emulation."""

    def __init__(self, scheduler_connector: Any, worker_connector: Any) -> None:
        self.provider = worker_connector.provider
        self.before: list[tuple[Any, Any]] = []
        self.after: list[tuple[Any, Any]] = []
        self.selected: Any = None
        self.fresh_layer_one_keys: Any = None
        self.scheduled: list[tuple[tuple[int, ...], int]] = []
        self.emulated: TritonCachedKV | None = None
        self._emulating = False
        self._wrap(scheduler_connector, worker_connector)

    def _pages(self) -> list[Any]:
        layers = {self.provider._layer_indices[name]: page for name, page in self.provider._kv_caches.items()}
        return [layers[index] for index in range(len(layers))]

    def _wrap(self, scheduler_connector: Any, worker_connector: Any) -> None:
        recompute, record = self.provider._recompute_cached_tokens, self.provider._write_recompute_telemetry
        build_meta, wait = scheduler_connector.build_connector_meta, worker_connector.wait_for_layer_load

        def copy_around_recompute(load: Any) -> None:
            pages = self._pages()
            slots = slot_mapping_from_blocks(load.blocks, block_size=BLOCK_SIZE, device=pages[0].device)
            cache = TritonCachedKV(pages, slots, block_size=BLOCK_SIZE)
            self.before = [tuple(part.clone() for part in cache.read(layer)) for layer in range(len(pages))]
            recompute(load)
            self.after = [tuple(part.clone() for part in cache.read(layer)) for layer in range(len(pages))]

        def keep_selection(load: Any, selection: Any, **options: Any) -> None:
            self.selected = selection.positions.clone()
            record(load, selection, **options)

        def note_blocks(scheduler_output: Any) -> Any:
            for request in scheduler_output.scheduled_new_reqs:
                self.scheduled.append((tuple(request.block_ids[0]), scheduler_output.num_scheduled_tokens[request.req_id]))
            return build_meta(scheduler_output)

        def wait_then_overwrite(layer_name: str) -> None:
            wait(layer_name)
            if self._emulating:
                self._overwrite(self.provider._layer_indices[layer_name])

        self.provider._recompute_cached_tokens = copy_around_recompute
        self.provider._write_recompute_telemetry = keep_selection
        scheduler_connector.build_connector_meta = note_blocks
        worker_connector.wait_for_layer_load = wait_then_overwrite

    def _overwrite(self, layer: int) -> None:
        tokens = len(self.before[0][0])
        if self.emulated is None:
            pages, (blocks, scheduled) = self._pages(), self.scheduled[-1]
            if scheduled <= tokens:
                raise RuntimeError("the emulated prompt must be scheduled in one step")
            slots = torch.tensor([block * BLOCK_SIZE + offset for block in blocks for offset in range(BLOCK_SIZE)], device=pages[0].device)
            self.emulated = TritonCachedKV(pages, slots[:tokens], block_size=BLOCK_SIZE)
        if layer == 1 and self.fresh_layer_one_keys is None:
            # Layer 0's KV depends only on each token, so these are full context's layer-1 keys.
            self.fresh_layer_one_keys = self.emulated.read(1)[0].clone()
        keep = torch.ones(tokens, dtype=torch.bool, device=self.selected.device)
        keep[self.selected] = False
        unselected = keep.nonzero()[:, 0]
        keys, values = self.before[layer]
        self.emulated.write(layer, unselected, keys[unselected], values[unselected])

    def emulate(self, generate: Any) -> tuple[Any, list[tuple[Any, Any]]]:
        self.emulated, self.fresh_layer_one_keys, self._emulating = None, None, True
        try:
            output = generate()
        finally:
            self._emulating = False
        assert self.emulated is not None
        return output, [tuple(part.clone() for part in self.emulated.read(layer)) for layer in range(len(self.before))]


def compare(probe: Probe, emulated: list[tuple[Any, Any]], *, method: str) -> dict[str, Any]:
    """Squared error against vLLM over the selected tokens, and the squared size of what recomputation changed."""

    selected, tokens = probe.selected, len(probe.before[0][0])
    keep = torch.ones(tokens, dtype=torch.bool, device=selected.device)
    keep[selected] = False
    row: dict[str, Any] = {"context_tokens": tokens, "recomputed_tokens": int(selected.numel())}
    row["unselected_unchanged"] = all(
        torch.equal(after[kind][keep], before[kind][keep])
        for before, after in zip(probe.before, probe.after, strict=True)
        for kind in (0, 1)
    )
    for kind, name in enumerate(("keys", "values")):
        error, change, size = [], [], []
        for before, after, reference in zip(probe.before, probe.after, emulated, strict=True):
            target = reference[kind][selected].double()
            error.append(float((after[kind][selected].double() - target).square().sum()))
            change.append(float((before[kind][selected].double() - target).square().sum()))
            size.append(float(target.square().sum()))
        row[name] = {"squared_error": error, "squared_change": change, "squared_size": size}
    if method == "cacheblend":
        change_per_token = (probe.fresh_layer_one_keys.float() - probe.before[1][0].float()).square().sum(dim=(1, 2))
        vllm_choice = set(select_highest(change_per_token, int(selected.numel())).tolist())
        row["selection_overlap_with_vllm"] = len(vllm_choice & set(selected.tolist())) / max(1, int(selected.numel()))
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--method", required=True, choices=("infoflow_kv", "cacheblend"))
    parser.add_argument("--input-jsonl", required=True)
    parser.add_argument("--handoff-manifest", required=True)
    parser.add_argument("--limit", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    args = parser.parse_args()

    from vllm import LLM, SamplingParams
    from vllm.config import KVTransferConfig
    from vllm.distributed.kv_transfer import get_kv_transfer_group
    from vllm_kv_injection.vllm_transfer_config import document_kv_transfer_config

    llm = LLM(
        model=MODEL, revision=REVISION, tokenizer_revision=REVISION, dtype="bfloat16", max_model_len=8192,
        max_num_batched_tokens=8192, max_num_seqs=1, block_size=BLOCK_SIZE, enforce_eager=True,
        gpu_memory_utilization=args.gpu_memory_utilization, kv_transfer_config=KVTransferConfig(**document_kv_transfer_config()),
    )
    probe = Probe(llm.llm_engine.engine_core.engine_core.scheduler.connector, get_kv_transfer_group())
    tokenizer = llm.get_tokenizer()
    scorer = quality_v2_scorer_registry().get(args.dataset)
    entries = {entry.example_id: entry for entry in read_benchmark_handoff_manifest_json(args.handoff_manifest).entries}
    rows = []
    for example in load_benchmark_jsonl(args.input_jsonl, dataset=args.dataset, limit=args.limit):
        prompt = tokenizer(build_prefill_prompt(example, scorer=scorer), add_special_tokens=False).input_ids
        params = {**entries[example.example_id].kv_transfer_params(), "document_kv.prompt_text_mode": "logical"}

        def generate(salt: str, transfer: dict[str, Any] | None) -> Any:
            sampling = SamplingParams(temperature=0, max_tokens=256, extra_args=None if transfer is None else {"kv_transfer_params": transfer})
            request = {"prompt_token_ids": prompt, "cache_salt": f"{example.example_id}-{salt}"}
            return llm.generate([request], sampling, use_tqdm=False)[0].outputs[0]

        served = generate("cachet", params)
        emulated, reference = probe.emulate(lambda: generate("emulation", None))
        rows.append(
            {
                "dataset": args.dataset, "method": args.method, "example_id": example.example_id,
                **compare(probe, reference, method=args.method),
                "same_output_tokens": list(served.token_ids) == list(emulated.token_ids),
            }
        )
        print(json.dumps({key: value for key, value in rows[-1].items() if key not in ("keys", "values")}), flush=True)
    Path(args.output).write_text(json.dumps({"rows": rows}, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
