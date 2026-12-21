"""Train and evaluate Attuner adapters for Qwen3-4B-Instruct-2507 on Cachet's Vanilla KV geometry.

Runs on one GPU in the Attuner reproduction's environment (torch 2.8.0,
transformers 4.57.1). Inputs come from ``build_training_data.py``: each example's
served Quality v2 prompt tokens and the end of each Vanilla KV segment.

Subcommands:

- ``teachers``: greedy full-prefill answers, up to 256 tokens, for training examples.
- ``train``: Attuner's recipe on one or more training sets: a rank-8 LoRA on the query
  projections of layers 0-35, AdamW at 2e-4, global batch 16, one epoch, forward KL
  from full prefill to the student over the teacher's response tokens.
- ``generate``: greedy answers, up to 256 tokens, for one canary dataset and one arm:
  ``full`` (full prefill), ``vanilla`` (Vanilla KV), or ``attuner`` (Vanilla KV read
  through an adapter).

The student encodes each Vanilla segment alone with the adapter off, at the
segment's true positions (the Attuner reproduction's geometry rule), then runs the
rest of the prompt and the response with the adapter on. That is what Cachet's vLLM
path serves with complete prefix coverage and merged weights.

Adapted from EIT-NLP/Agentic-Context-KV-Reuse at 249045b4 (Apache-2.0; see
ATTUNER_LICENSE): the LoRA wrapper and adapter files follow src/attuner/lora.py,
the cache helpers src/attuner/cache.py, and the loss and optimizer
src/attuner/train.py.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import inspect
import json
import random
import time
from pathlib import Path
from typing import Iterator, Sequence

import torch
from torch import nn

RANK = 8
ALPHA = 16.0
LAYERS = (0, 35)
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01
GLOBAL_BATCH = 16
MAX_GRAD_NORM = 1.0
EPOCHS = 1
SEED = 20260918
MAX_NEW_TOKENS = 256
ARMS = ("full", "vanilla", "attuner")
CacheTensors = tuple[tuple[torch.Tensor, torch.Tensor], ...]


class Example:
    def __init__(self, example_id: str, prompt: list[int], segment_ends: list[int]) -> None:
        if not segment_ends or segment_ends[-1] >= len(prompt) or sorted(set(segment_ends)) != segment_ends or segment_ends[0] <= 0:
            raise ValueError(f"{example_id}: segment ends must rise strictly inside the prompt")
        self.example_id, self.prompt, self.segment_ends = example_id, prompt, segment_ends

    @property
    def cached_length(self) -> int:
        return self.segment_ends[-1]


def load_examples(tokens_npz: Path, ids_json: Path) -> list[Example]:
    import numpy as np

    data = np.load(tokens_npz)
    ids = json.loads(ids_json.read_text(encoding="utf-8"))
    tokens, offsets = data["tokens"], data["offsets"]
    ends, end_offsets = data["segment_ends"], data["segment_offsets"]
    if len(ids) != len(offsets) - 1 or len(ids) != len(end_offsets) - 1:
        raise ValueError("token file and id list disagree")
    return [
        Example(ids[i], tokens[offsets[i]:offsets[i + 1]].tolist(), ends[end_offsets[i]:end_offsets[i + 1]].tolist())
        for i in range(len(ids))
    ]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=5 ** 0.5)
        self.enabled = True

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        result = self.base(inputs)
        if not self.enabled:
            return result
        return result + nn.functional.linear(nn.functional.linear(inputs, self.lora_a), self.lora_b) * self.scale


def install_q_lora(model: nn.Module, *, rank: int = RANK, alpha: float = ALPHA, layers: tuple[int, int] = LAYERS) -> dict[str, LoRALinear]:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    blocks = model.model.layers
    modules = {}
    for index in range(layers[0], layers[1] + 1):
        attention = blocks[index].self_attn
        projection = attention.q_proj
        wrapper = LoRALinear(projection, rank, alpha).to(device=projection.weight.device, dtype=projection.weight.dtype)
        attention.q_proj = wrapper
        modules[f"{index}.q_proj"] = wrapper
    return modules


@contextlib.contextmanager
def adapter(modules: dict[str, LoRALinear] | None, enabled: bool) -> Iterator[None]:
    previous = {key: module.enabled for key, module in (modules or {}).items()}
    try:
        for module in (modules or {}).values():
            module.enabled = enabled
        yield
    finally:
        for key, module in (modules or {}).items():
            module.enabled = previous[key]


def save_adapter(path: Path, modules: dict[str, LoRALinear], config: dict) -> str:
    path.mkdir(parents=True, exist_ok=True)
    state = {}
    for key, module in modules.items():
        state[f"{key}.lora_a"] = module.lora_a.detach().cpu()
        state[f"{key}.lora_b"] = module.lora_b.detach().cpu()
    torch.save(state, path / "adapter.pt")
    (path / "adapter_config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return hashlib.sha256((path / "adapter.pt").read_bytes()).hexdigest()


def load_adapter(model: nn.Module, path: Path) -> dict[str, LoRALinear]:
    config = json.loads((path / "adapter_config.json").read_text(encoding="utf-8"))
    modules = install_q_lora(model, rank=int(config["rank"]), alpha=float(config["alpha"]), layers=tuple(config["layers"]))
    state = torch.load(path / "adapter.pt", map_location="cpu", weights_only=True)
    for key, module in modules.items():
        module.lora_a.data.copy_(state[f"{key}.lora_a"].to(module.lora_a))
        module.lora_b.data.copy_(state[f"{key}.lora_b"].to(module.lora_b))
    return modules


def _cache_tensors(cache) -> CacheTensors:
    if cache is None:
        return ()
    if hasattr(cache, "layers"):
        return tuple((layer.keys, layer.values) for layer in cache.layers)
    if hasattr(cache, "key_cache"):
        return tuple(zip(cache.key_cache, cache.value_cache))
    return tuple((layer[0], layer[1]) for layer in cache.to_legacy_cache())


def _cache_object(cache: CacheTensors, config):
    from transformers.cache_utils import DynamicCache

    if not cache:
        return None
    try:
        result = DynamicCache(config=config)
    except TypeError:
        result = DynamicCache()
    for index, (key, value) in enumerate(cache):
        result.update(key, value, index)
    return result


def concat_caches(parts: Sequence[CacheTensors]) -> CacheTensors:
    parts = [part for part in parts if part]
    if len(parts) == 1:
        return parts[0]
    return tuple(tuple(torch.cat([part[layer][kind] for part in parts], dim=-2) for kind in range(2)) for layer in range(len(parts[0])))


def forward_tokens(model, tokens: Sequence[int], *, cache: CacheTensors = (), position_start: int, last_logits_only: bool = False):
    device = next(model.parameters()).device
    past = int(cache[0][0].shape[-2]) if cache else 0
    inputs = torch.tensor([list(tokens)], dtype=torch.long, device=device)
    kwargs = dict(
        input_ids=inputs,
        position_ids=torch.arange(position_start, position_start + len(tokens), device=device)[None, :],
        attention_mask=torch.ones((1, past + len(tokens)), dtype=torch.long, device=device),
        past_key_values=_cache_object(cache, model.config),
        use_cache=True,
        return_dict=True,
    )
    parameters = inspect.signature(model.forward).parameters
    if "cache_position" in parameters:
        kwargs["cache_position"] = torch.arange(past, past + len(tokens), device=device)
    if last_logits_only and "logits_to_keep" in parameters:
        kwargs["logits_to_keep"] = 1
    output = model(**kwargs)
    logits = output.logits[:, -1:, :] if last_logits_only else output.logits
    return logits, _cache_tensors(output.past_key_values)


def vanilla_cache(model, example: Example, modules: dict[str, LoRALinear] | None) -> CacheTensors:
    """Each segment encoded alone, adapter off, at its true positions."""

    parts, start = [], 0
    with torch.no_grad(), adapter(modules, False):
        for end in example.segment_ends:
            _, cache = forward_tokens(model, example.prompt[start:end], position_start=start)
            parts.append(tuple((key.detach(), value.detach()) for key, value in cache))
            start = end
    return concat_caches(parts)


def prompt_state(model, example: Example, arm: str, modules: dict[str, LoRALinear] | None, *, grad: bool = False):
    """Last-position logits and the cache after the whole prompt for one arm."""

    if arm == "full":
        with torch.set_grad_enabled(grad), adapter(modules, False):
            return forward_tokens(model, example.prompt, position_start=0, last_logits_only=True)
    cache = vanilla_cache(model, example, modules)
    with torch.set_grad_enabled(grad), adapter(modules, arm == "attuner"):
        return forward_tokens(model, example.prompt[example.cached_length:], cache=cache, position_start=example.cached_length,
                              last_logits_only=True)


def response_logits(model, example: Example, arm: str, modules, response: Sequence[int], *, grad: bool) -> torch.Tensor:
    """Logits that predict each response token, teacher-forced."""

    logits, cache = prompt_state(model, example, arm, modules, grad=grad)
    pieces = [logits[:, -1:, :]]
    if len(response) > 1:
        with torch.set_grad_enabled(grad), adapter(modules, arm == "attuner"):
            continuation, _ = forward_tokens(model, response[:-1], cache=cache, position_start=len(example.prompt))
        pieces.append(continuation)
    return torch.cat(pieces, dim=1)


def kl_loss(model, example: Example, modules: dict[str, LoRALinear], response: Sequence[int]) -> torch.Tensor:
    """Forward KL(p_full || p_attuner) over the teacher's response tokens, averaged per token."""

    with torch.no_grad():
        log_teacher = response_logits(model, example, "full", modules, response, grad=False).float().log_softmax(-1)
    log_student = response_logits(model, example, "attuner", modules, response, grad=True).float().log_softmax(-1)
    return (log_teacher.exp() * (log_teacher - log_student)).sum(-1).mean()


def generate(model, example: Example, arm: str, modules, eos_ids: set[int], max_new_tokens: int = MAX_NEW_TOKENS) -> dict:
    with torch.no_grad():
        logits, cache = prompt_state(model, example, arm, modules)
        tokens, finish = [], "length"
        with adapter(modules, arm == "attuner"):
            for step in range(max_new_tokens):
                token = int(logits[0, -1].argmax())
                tokens.append(token)
                if token in eos_ids:
                    finish = "stop"
                    break
                if step + 1 < max_new_tokens:
                    logits, cache = forward_tokens(model, [token], cache=cache, position_start=len(example.prompt) + step)
    return {"example_id": example.example_id, "response_token_ids": tokens, "finish_reason": finish, "output_tokens": len(tokens)}


def load_model(model_dir: Path, device: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa",
                                                 local_files_only=True, low_cpu_mem_usage=True).to(device).eval()
    generation = json.loads((model_dir / "generation_config.json").read_text(encoding="utf-8"))
    eos = generation.get("eos_token_id")
    return model, set(eos if isinstance(eos, list) else [eos])


def append_jsonl(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def run_generation(model, examples: list[Example], arm: str, modules, eos_ids: set[int], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    done = {row["example_id"] for row in read_jsonl(output)}
    for example in examples:
        if example.example_id in done:
            continue
        row = generate(model, example, arm, modules, eos_ids)
        append_jsonl(output, {**row, "arm": arm})


def train(model, examples: list[Example], teachers: dict[str, list[int]], output: Path, config: dict, log) -> str:
    torch.manual_seed(SEED)
    modules = install_q_lora(model, rank=RANK, alpha=ALPHA, layers=LAYERS)
    params = [p for module in modules.values() for p in (module.lora_a, module.lora_b)]
    optimizer = torch.optim.AdamW(params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    order = list(range(len(examples)))
    batches = []
    for epoch in range(EPOCHS):
        random.Random(SEED + epoch).shuffle(order)
        batches += [order[start:start + GLOBAL_BATCH] for start in range(0, len(order), GLOBAL_BATCH)]
    started = time.time()
    for update, batch in enumerate(batches, start=1):
        optimizer.zero_grad(set_to_none=True)
        total = 0.0
        for index in batch:
            example = examples[index]
            loss = kl_loss(model, example, modules, teachers[example.example_id])
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss on {example.example_id}")
            (loss / len(batch)).backward()
            total += float(loss.detach())
        norm = float(torch.nn.utils.clip_grad_norm_(params, MAX_GRAD_NORM))
        optimizer.step()
        log({"update": update, "updates": len(batches), "mean_kl": total / len(batch), "gradient_norm": norm,
             "elapsed_seconds": round(time.time() - started, 1)})
    return save_adapter(output, modules, config)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("teachers", "train", "generate"))
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--datasets", required=True, help="comma-separated input names, e.g. train-hotpotqa")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--teacher-dir", type=Path)
    parser.add_argument("--limit", type=int, help="first N examples of each input (teacher pilot only)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.limit is not None and args.command != "teachers":
        raise SystemExit("--limit is for the teacher pilot only")
    model, eos_ids = load_model(args.model_dir, args.device)
    names = args.datasets.split(",")
    examples = [example for name in names
                for example in load_examples(args.data_dir / f"{name}.tokens.npz", args.data_dir / f"{name}.ids.json")[:args.limit]]
    if args.command == "teachers":
        run_generation(model, examples, "full", None, eos_ids, args.output)
        return 0
    if args.command == "generate":
        if (args.arm == "attuner") != (args.adapter is not None):
            raise SystemExit("--adapter is required for, and only for, --arm attuner")
        modules = load_adapter(model, args.adapter) if args.adapter else None
        run_generation(model, examples, args.arm, modules, eos_ids, args.output)
        return 0
    teachers = {}
    for name in names:
        for row in read_jsonl(args.teacher_dir / f"{name}.jsonl"):
            teachers[row["example_id"]] = row["response_token_ids"]
    missing = [example.example_id for example in examples if example.example_id not in teachers]
    if missing:
        raise SystemExit(f"{len(missing)} training examples have no teacher answer")
    config = {"rank": RANK, "alpha": ALPHA, "layers": list(LAYERS), "target": "q_proj", "learning_rate": LEARNING_RATE,
              "weight_decay": WEIGHT_DECAY, "global_batch": GLOBAL_BATCH, "epochs": EPOCHS, "seed": SEED,
              "max_grad_norm": MAX_GRAD_NORM, "datasets": names, "examples": len(examples), "geometry": "true_positions",
              "objective": "forward KL(full || attuner) over greedy full-prefill responses"}
    args.output.mkdir(parents=True, exist_ok=True)
    log_path = args.output / "train_log.jsonl"

    def log(row: dict) -> None:
        append_jsonl(log_path, row)

    digest = train(model, examples, teachers, args.output, config, log)
    (args.output / "COMPLETE").write_text(json.dumps({"adapter_sha256": digest}) + "\n", encoding="utf-8")
    print(json.dumps({"adapter_sha256": digest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
