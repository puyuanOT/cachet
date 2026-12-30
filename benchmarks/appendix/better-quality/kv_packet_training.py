"""Train KV Packet's header and trailer vectors on Cachet's Quality v2 prompts, by the authors' recipe.

    kv_packet_training.py inputs --examples train-hotpotqa.jsonl --tokenizer DIR --output train-hotpotqa-wrapped.npz
    kv_packet_training.py train --model-dir DIR --prompts train-hotpotqa.tokens.npz --ids train-hotpotqa.ids.json \
        --wrapped train-hotpotqa-wrapped.npz --teachers train-hotpotqa.jsonl --output DIR [--passes N]

``inputs`` runs on CPU with Cachet installed. It writes each example's served KV Packet prompt, in which
one placeholder token stands for each trained vector, and the end of each segment: the preamble, then
one wrapped document each. Every segment is tokenized alone and must compose to the served prompt.

``train`` needs torch and transformers only. For each example it runs the whole wrapped prompt and
the teacher's answer in one pass. A segment attends only to itself; the question and the answer attend to
everything before them. That is the KV Cachet serves: each document computed alone from its own start,
then rotated to its place in the prompt. The loss is KL from full prefill's logits on the plain prompt,
summed over the answer's tokens. Only the vectors are trained.

Follows ``run_train_filler.py`` and ``kv_packet/`` of ChuangtaoChen-TUM/KVPacket at abc8d2c7: vectors
start from the embedding table's mean and spread, AdamW without weight decay, a learning rate that falls
linearly to 0, and gradients summed over a batch. The authors keep the teacher's logits; here they are
computed again each time, because 4,000 answers' logits do not fit in memory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

HEADER_LEN = TRAILER_LEN = 8
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.0
BATCH = 64
PASSES = 15360
SEED = 42
PLACEHOLDER = "<|fim_pad|>"
CHECKPOINT_ABOVE_TOKENS = 3000


def write_inputs(examples_jsonl: Path, tokenizer: Any, output: Path) -> dict[str, Any]:
    import numpy as np

    from document_kv_cache.benchmark_runner import load_benchmark_jsonl
    from document_kv_cache.benchmarks import benchmark_cache_prefix_segments, benchmark_served_prompt
    from document_kv_cache.kv_packet import KV_PACKET_DEFAULT_PLACEHOLDER

    if KV_PACKET_DEFAULT_PLACEHOLDER != PLACEHOLDER:
        raise SystemExit("Cachet serves KV Packet with another placeholder")

    def encode(text: str) -> list[int]:
        return list(tokenizer(text, add_special_tokens=False)["input_ids"])

    def wrap(text: str) -> str:
        return PLACEHOLDER * HEADER_LEN + text + PLACEHOLDER * TRAILER_LEN

    (placeholder,) = encode(PLACEHOLDER)
    tokens, offsets, ends, end_offsets = [], [0], [], [0]
    for example in load_benchmark_jsonl(examples_jsonl):
        prompt, cursor = encode(benchmark_served_prompt(example, wrap_document=wrap)), 0
        for _, text in benchmark_cache_prefix_segments(example, wrap_document=wrap):
            segment = encode(text)
            if prompt[cursor : cursor + len(segment)] != segment:
                raise ValueError(f"{example.example_id}: segments do not compose to a prefix of the served prompt")
            cursor += len(segment)
            ends.append(cursor)
        if cursor >= len(prompt):
            raise ValueError(f"{example.example_id}: nothing follows the cached prefix")
        tokens += prompt
        offsets.append(len(tokens))
        end_offsets.append(len(ends))
    np.savez(output, tokens=np.asarray(tokens, dtype=np.int32), offsets=np.asarray(offsets, dtype=np.int64), segment_ends=np.asarray(ends, dtype=np.int32), segment_offsets=np.asarray(end_offsets, dtype=np.int64), placeholder=np.asarray(placeholder))
    return {"examples": len(offsets) - 1, "longest": max(b - a for a, b in zip(offsets, offsets[1:])), "sha256": hashlib.sha256(output.read_bytes()).hexdigest()}


def rows(data: Any, values: str, offsets: str) -> list[list[int]]:
    flat, bounds = data[values], data[offsets]
    return [flat[start:end].tolist() for start, end in zip(bounds, bounds[1:])]


def segment_mask(segments: Sequence[int], length: int, device: Any) -> Any:
    """``[1, 1, length, length]``: causal inside each segment, and everything before for what follows the segments."""

    import torch

    mask = torch.zeros((length, length), dtype=torch.bool, device=device)
    start = 0
    for end in segments:
        mask[start:end, start:end] = True
        start = end
    mask[start:] = True
    return mask.tril_()[None, None]


class Vectors:
    """The trained vectors, in float32, and where a wrapped prompt puts them."""

    def __init__(self, embeddings: Any, placeholder: int) -> None:
        import torch

        generator = torch.Generator().manual_seed(SEED)
        weight = embeddings.weight.detach().float()
        mean, std = float(weight.mean()), float(weight.std())
        self.placeholder, self.embeddings = placeholder, embeddings
        self.header, self.trailer = (
            (mean + std * torch.randn((1, length, embeddings.weight.shape[1]), generator=generator)).to(embeddings.weight.device).requires_grad_() for length in (HEADER_LEN, TRAILER_LEN)
        )

    def embed(self, tokens: Any) -> Any:
        """Token embeddings with each run of placeholders replaced by the header or trailer it stands for."""

        import torch

        slots = (tokens == self.placeholder).nonzero().flatten()
        vectors = torch.cat((self.header[0], self.trailer[0]))
        if len(slots) == 0 or len(slots) % len(vectors):
            raise ValueError("a wrapped prompt must hold whole header and trailer runs")
        with torch.no_grad():
            embedded = self.embeddings(tokens)
        return embedded.index_copy(0, slots, vectors.repeat(len(slots) // len(vectors), 1).to(embedded.dtype))


def student_logits(model: Any, vectors: Vectors, wrapped: Sequence[int], segments: Sequence[int], answer: Sequence[int]) -> Any:
    """Logits that predict each answer token, teacher-forced."""

    import torch

    device = vectors.header.device
    embedded = vectors.embed(torch.tensor([*wrapped, *answer[:-1]], device=device))
    # Without this the longest prompts need more than the GPU's memory. The model has no dropout, so training mode changes nothing else.
    model.train(len(embedded) > CHECKPOINT_ABOVE_TOKENS)
    output = model(inputs_embeds=embedded[None], attention_mask=segment_mask(segments, len(embedded), device), position_ids=torch.arange(len(embedded), device=device)[None], use_cache=False, logits_to_keep=len(answer))
    return output.logits[0]


def teacher_logits(model: Any, prompt: Sequence[int], answer: Sequence[int], device: Any) -> Any:
    import torch

    model.eval()
    with torch.no_grad():
        return model(input_ids=torch.tensor([[*prompt, *answer[:-1]]], device=device), use_cache=False, logits_to_keep=len(answer)).logits[0]


def kl_loss(model: Any, vectors: Vectors, example: dict[str, list[int]]) -> Any:
    """KL(full prefill || KV Packet), summed over the answer's tokens."""

    teacher = teacher_logits(model, example["prompt"], example["answer"], vectors.header.device).float().log_softmax(-1)
    student = student_logits(model, vectors, example["wrapped"], example["segments"], example["answer"]).float().log_softmax(-1)
    return (teacher.exp() * (teacher - student)).sum()


def schedule(examples: int, passes: int) -> Iterator[list[int]]:
    """Batches over as many shuffled passes through the examples as ``passes`` needs."""

    rng, order, stream = random.Random(SEED), list(range(examples)), []
    while len(stream) < passes:
        rng.shuffle(order)
        stream += order
    yield from (stream[start : min(start + BATCH, passes)] for start in range(0, passes, BATCH))


def train(model: Any, vectors: Vectors, examples: Sequence[dict[str, list[int]]], passes: int, log: Any) -> None:
    import torch

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    optimizer = torch.optim.AdamW([vectors.header, vectors.trailer], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    batches = list(schedule(len(examples), passes))
    linear = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.0, total_iters=len(batches))
    # The longest example goes first, for its memory only: its gradient is dropped.
    kl_loss(model, vectors, max(examples, key=lambda example: len(example["wrapped"]) + len(example["answer"]))).backward()
    optimizer.zero_grad()
    started = time.time()
    for update, batch in enumerate(batches, start=1):
        total = tokens = 0.0
        for index in batch:
            loss = kl_loss(model, vectors, examples[index])
            if not torch.isfinite(loss):
                raise SystemExit(f"non-finite loss on example {index}")
            loss.backward()
            total, tokens = total + float(loss.detach()), tokens + len(examples[index]["answer"])
        optimizer.step()
        linear.step()
        optimizer.zero_grad()
        log({"update": update, "updates": len(batches), "examples": len(batch), "kl_per_token": total / tokens, "elapsed_s": round(time.time() - started, 1)})


def load_examples(prompts: Path, ids: Path, wrapped: Path, teachers: Path) -> tuple[list[dict[str, list[int]]], int]:
    import numpy as np

    plain, served = np.load(prompts), np.load(wrapped)
    answers = {row["example_id"]: row["response_token_ids"] for row in map(json.loads, teachers.read_text(encoding="utf-8").splitlines())}
    names = json.loads(ids.read_text(encoding="utf-8"))
    columns = (rows(plain, "tokens", "offsets"), rows(served, "tokens", "offsets"), rows(served, "segment_ends", "segment_offsets"))
    if {len(column) for column in columns} != {len(names)} or not set(names) <= set(answers):
        raise SystemExit("prompts, wrapped prompts, and teacher answers must cover the same examples")
    return [{"prompt": prompt, "wrapped": wrap, "segments": segments, "answer": answers[name]} for name, prompt, wrap, segments in zip(names, *columns, strict=True)], int(served["placeholder"])


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    inputs = commands.add_parser("inputs")
    inputs.add_argument("--examples", required=True, type=Path)
    inputs.add_argument("--tokenizer", required=True)
    inputs.add_argument("--tokenizer-revision")
    inputs.add_argument("--output", required=True, type=Path)
    training = commands.add_parser("train")
    for name in ("model-dir", "prompts", "ids", "wrapped", "teachers", "output"):
        training.add_argument(f"--{name}", required=True, type=Path)
    training.add_argument("--passes", type=int, default=PASSES, help="single-example passes; fewer only for the timing pilot")
    training.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.command == "inputs":
        from transformers import AutoTokenizer

        print(json.dumps(write_inputs(args.examples, AutoTokenizer.from_pretrained(args.tokenizer, revision=args.tokenizer_revision), args.output)))
        return 0
    import torch
    from transformers import AutoModelForCausalLM

    examples, placeholder = load_examples(args.prompts, args.ids, args.wrapped, args.teachers)
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True).to(args.device)
    if model.config.attention_dropout:
        raise SystemExit("training mode would add dropout")
    vectors = Vectors(model.get_input_embeddings(), placeholder)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "train_log.jsonl").open("w", encoding="utf-8") as handle:

        def log(row: dict[str, Any]) -> None:
            handle.write(json.dumps(row) + "\n")
            handle.flush()

        train(model, vectors, examples, args.passes, log)
    config = {
        "header_len": HEADER_LEN, "trailer_len": TRAILER_LEN, "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH, "example_passes": args.passes, "examples": len(examples), "seed": SEED,
        "schedule": "linear to 0", "objective": "KL(full prefill || KV Packet), summed over the teacher's answer", "wrapped_prompts_sha256": hashlib.sha256(args.wrapped.read_bytes()).hexdigest(),
        "teachers_sha256": hashlib.sha256(args.teachers.read_bytes()).hexdigest(),
    }
    torch.save({"header": vectors.header.detach().cpu(), "trailer": vectors.trailer.detach().cpu(), "train_config": config}, args.output / "8_8.pt")
    peak = torch.cuda.max_memory_allocated() if args.device == "cuda" else None
    (args.output / "train_config.json").write_text(json.dumps({**config, "peak_gpu_bytes": peak}, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
