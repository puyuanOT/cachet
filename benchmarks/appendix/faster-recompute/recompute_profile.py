"""Time InfoFlow KV's selection and recomputation in Cachet and in the authors' code, on one GPU.

    recompute_profile.py job --run-label LABEL --output-dir DIR --wheel WHEEL=SHA256 --script THIS=SHA256 \
        --inputs CONTEXTS.jsonl=SHA256 --segment-tokenizer upstream_reference.py=SHA256 \
        --upstream-driver DRIVER=SHA256 --upstream-args-json JSON
    recompute_profile.py ours --inputs CONTEXTS.jsonl --output ours.json
    recompute_profile.py authors --upstream-llm-dir DIR --model-dir DIR --inputs CONTEXTS.jsonl --output authors.json

``CONTEXTS.jsonl`` holds token ids: each context's cached segments, its question, and the rest
of its prompt. ``job`` runs the other two on one node, each in its own pinned environment.
Every reported time waits for the GPU before it starts and before it ends.

- ``authors``: the authors' scorer, token choice, and recomputation, unchanged.
- ``ours``: Cachet's, on the model vLLM has loaded and pages in vLLM's layout. It times the
  whole, then each stage, then the whole with one lead applied at a time: FlashInfer's
  attention, which takes grouped KV heads and a mask packed once, in place of repeated heads
  and a dense mask per layer; and reading a layer as one slice where its blocks are contiguous.

``ours`` fills the pages with random KV. The number of tokens recomputed depends only on the
context's length, so no time depends on the values. The leads exist only in this process.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

RECORD_TYPE = "cachet.recompute_profile.v1"
MODEL, REVISION = "Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554"
RATIO, SCORING_LAYERS, BLOCK_SIZE = 0.15, (22, 23, 24, 25), 16
LEADS = {"today": (), "flashinfer": ("attention",), "slice_read": ("read",), "both": ("attention", "read")}
# The second profile's variants. ``sdpa_N`` and ``flashinfer_N`` recompute in N chunks and leave scoring on
# today's attention, so the chosen tokens cannot change; ``rotary`` computes the rotary factors once per pass.
SECOND = {
    "today": (), "rotary_once": ("rotary",), "sdpa_8_chunks": ("sdpa_8",), "flashinfer_8_chunks": ("flashinfer_8",), "sdpa_8_all": ("sdpa_8", "rotary", "read"),
    "flashinfer_4_all": ("flashinfer_4", "rotary", "read"), "flashinfer_8_all": ("flashinfer_8", "rotary", "read"), "flashinfer_16_all": ("flashinfer_16", "rotary", "read"),
}
VARIANTS = {"first": LEADS, "second": SECOND}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_contexts(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class Clock:
    """Seconds per stage, with the GPU idle at both ends of each."""

    def __init__(self, synchronize: Callable[[], None]) -> None:
        self._synchronize, self.stages = synchronize, {}  # type: ignore[var-annotated]

    def timed(self, stage: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def run(*args: Any, **options: Any) -> Any:
            self._synchronize()
            started = time.perf_counter()
            result = function(*args, **options)
            self._synchronize()
            self.stages[stage] = self.stages.get(stage, 0.0) + time.perf_counter() - started
            return result

        return run


def flashinfer_attention(kernel: Callable[..., Any], parts: int = 2) -> Callable[..., Any]:
    """``cached_attention`` through FlashInfer's kernel; each request's mask is packed once for all its layers."""

    import torch

    # The positions whose masks are held, by identity: every layer of one pass gets the same tensor.
    held: list[Any] = [None, []]

    def packed(positions: Any) -> list[tuple[int, int, int, Any]]:
        if held[0] is not positions:
            chunks, rows = [], int(positions.numel())
            for start in range(0, rows, -(-rows // parts)):
                end = min(start + -(-rows // parts), rows)
                visible = int(positions[end - 1]) + 1
                allowed = (positions[start:end, None] >= torch.arange(visible, device=positions.device)[None]).flatten()
                padded = torch.nn.functional.pad(allowed, (0, -len(allowed) % 8)).view(-1, 8).to(torch.uint8)
                weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8, device=positions.device)
                chunks.append((start, end, visible, (padded * weights).sum(dim=1, dtype=torch.uint8)))
            held[:] = positions, chunks
        return held[1]

    def attend(query: Any, key: Any, value: Any, query_positions: Any) -> Any:
        return torch.cat([
            kernel(query[start:end].contiguous(), key[:visible].contiguous(), value[:visible].contiguous(), packed_custom_mask=mask, causal=False, kv_layout="NHD").flatten(1)
            for start, end, visible, mask in packed(query_positions)
        ])

    return attend


def sdpa_attention(parts: int) -> Callable[..., Any]:
    """Today's attention in ``parts`` chunks of rows."""

    from vllm_kv_injection import selective_recompute as sr

    today = sr.cached_attention

    def attend(query: Any, key: Any, value: Any, query_positions: Any) -> Any:
        rows, sr.ATTENTION_ROW_CHUNK = sr.ATTENTION_ROW_CHUNK, -(-len(query) // parts)
        try:
            return today(query, key, value, query_positions)
        finally:
            sr.ATTENTION_ROW_CHUNK = rows

    return attend


def while_recomputing(recompute_selection: Callable[..., Any], scoring: Callable[..., Any], fast: Callable[..., Any]) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """``recompute_selection`` and an attention that is ``fast`` inside it and ``scoring`` outside."""

    inside = [False]

    def attend(*args: Any) -> Any:
        return (fast if inside[0] else scoring)(*args)

    def recompute(*args: Any) -> Any:
        inside[0] = True
        try:
            return recompute_selection(*args)
        finally:
            inside[0] = False

    return recompute, attend


def rotary_once() -> Callable[..., Any]:
    """``_rotated`` with the rotary factors computed once for all layers of a pass, which share their positions tensor."""

    from document_kv_cache.rope import apply_rope_to_keys, rope_cos_sin

    held: list[Any] = [None, {}]

    def rotated(ops: Any, query: Any, key: Any, value: Any, positions: Any) -> tuple[Any, Any, Any]:
        if held[0] is not positions:
            cos, sin = rope_cos_sin(positions, head_dim=int(key.shape[-1]), rope_theta=ops.rope_theta, device=key.device, rotary_dim=ops.rotary_dim)
            held[:] = positions, {"rotary_dim": ops.rotary_dim, "cos": cos, "sin": sin}
        return apply_rope_to_keys(query, **held[1]), apply_rope_to_keys(key, **held[1]), value

    return rotated


def slice_read(cache_class: type) -> Callable[..., Any]:
    """``TritonCachedKV.read`` as one slice of the page where the context's blocks are contiguous."""

    gather = cache_class.read  # type: ignore[attr-defined]

    def read(self: Any, layer: int) -> tuple[Any, Any]:
        if not hasattr(self, "_first_block"):
            blocks = self._blocks[::BLOCK_SIZE]
            self._first_block = int(blocks[0]) if bool((blocks.diff() == 1).all()) else None
        if self._first_block is None:
            return gather(self, layer)
        blocks = -(-self.token_count // BLOCK_SIZE)
        rows = self._pages[layer][self._first_block : self._first_block + blocks].transpose(1, 2).flatten(0, 1)[: self.token_count]
        head_dim = rows.shape[-1] // 2
        return rows[..., :head_dim], rows[..., head_dim:]

    return read


@contextlib.contextmanager
def applied(leads: Sequence[str], kernel: Callable[..., Any] | None) -> Iterator[None]:
    """Cachet's recomputation runs with these leads inside this block."""

    from vllm_kv_injection import selective_recompute as sr

    attention, read, rotated, recomputation = sr.cached_attention, sr.TritonCachedKV.read, sr._rotated, sr.recompute_selection
    if "attention" in leads:
        assert kernel is not None
        sr.cached_attention = flashinfer_attention(kernel)
    for lead in leads:
        name, _, chunks = lead.partition("_")
        if chunks:
            fast = sdpa_attention(int(chunks)) if name == "sdpa" else flashinfer_attention(kernel, int(chunks))  # type: ignore[arg-type]
            sr.recompute_selection, sr.cached_attention = while_recomputing(recomputation, attention, fast)
    if "rotary" in leads:
        sr._rotated = rotary_once()
    if "read" in leads:
        sr.TritonCachedKV.read = slice_read(sr.TritonCachedKV)  # type: ignore[method-assign]
    try:
        yield
    finally:
        sr.cached_attention, sr.TritonCachedKV.read, sr._rotated, sr.recompute_selection = attention, read, rotated, recomputation  # type: ignore[method-assign]


@contextlib.contextmanager
def stage_clock(clock: Clock, ops: Any) -> Iterator[None]:
    """Times each stage of selection and recomputation. Stage times include the waits, so they sum to more than the whole."""

    from vllm_kv_injection import selective_recompute as sr

    kept = {name: getattr(sr, name) for name in ("cached_attention", "_question_attention_norm", "_rotated", "select_highest")}
    read, write = sr.TritonCachedKV.read, sr.TritonCachedKV.write
    methods = {name: getattr(ops, name) for name in ("embed", "project", "finish")}
    for name, function in kept.items():
        setattr(sr, name, clock.timed(name.strip("_"), function))
    sr.TritonCachedKV.read, sr.TritonCachedKV.write = clock.timed("read", read), clock.timed("write", write)  # type: ignore[method-assign]
    for name, function in methods.items():
        setattr(ops, name, clock.timed(name, function))
    try:
        yield
    finally:
        for name, function in kept.items():
            setattr(sr, name, function)
        sr.TritonCachedKV.read, sr.TritonCachedKV.write = read, write  # type: ignore[method-assign]
        for name in methods:
            delattr(ops, name)


def recompute(ops: Any, pages: Sequence[Any], slots: Any, context: dict[str, Any], device: Any, scoring_layers: Sequence[int]) -> Any:
    """Cachet's token selection and recomputation of one context, as the vLLM provider runs them. Returns the selection."""

    import torch

    from vllm_kv_injection import selective_recompute as sr

    token_ids = [token for segment in context["segments"] for token in segment][: int(slots.numel())]
    prepared = sr.RecomputeContext(
        ops=ops, cache=sr.TritonCachedKV(pages, slots, block_size=BLOCK_SIZE), token_ids=torch.tensor(token_ids, device=device),
        question_ids=torch.tensor(context["question"], device=device), first_segment_tokens=len(context["segments"][0]),
    )
    with torch.inference_mode():
        selection = sr.select_infoflow(prepared, ratio=RATIO, scoring_layers=scoring_layers)
        sr.recompute_selection(ops, prepared.cache, selection)
    return selection


def agreement(ops: Any, contexts: Sequence[dict[str, Any]], *, device: Any, dtype: Any, kv_heads: int, head_dim: int, kernel: Callable[..., Any] | None, scoring_layers: Sequence[int] = SCORING_LAYERS, leads: dict[str, tuple[str, ...]] = LEADS) -> dict[str, Any]:
    """Each lead against today's code on the first context, from the same pages: tokens chosen by both, and the relative error of the KV written."""

    import torch

    context, results = contexts[0], {}
    tokens = sum(map(len, context["segments"])) // BLOCK_SIZE * BLOCK_SIZE
    slots = torch.arange(BLOCK_SIZE, BLOCK_SIZE + tokens, device=device)
    for lead, parts in leads.items():
        generator = torch.Generator(device=device).manual_seed(0)
        pages = [torch.randn((tokens // BLOCK_SIZE + 1, kv_heads, BLOCK_SIZE, 2 * head_dim), dtype=dtype, device=device, generator=generator) for _ in range(ops.num_layers)]
        with applied(parts, kernel):
            selection = recompute(ops, pages, slots, context, device, scoring_layers)
        results[lead] = set(selection.positions.tolist()), [page.float().cpu() for page in pages]
        del pages
    chosen, written = results["today"]
    size = sum(float(page.square().sum()) for page in written)
    return {
        lead: {
            "same_tokens": len(chosen & mine), "tokens": len(chosen),
            "kv_relative_error": (sum(float((a - b).square().sum()) for a, b in zip(pages, written, strict=True)) / size) ** 0.5,
        }
        for lead, (mine, pages) in results.items()
    }


def measure_ours(
    ops: Any, contexts: Sequence[dict[str, Any]], *, device: Any, dtype: Any, kv_heads: int, head_dim: int, kernel: Callable[..., Any] | None,
    synchronize: Callable[[], None], repeats: int, scoring_layers: Sequence[int] = SCORING_LAYERS, leads: dict[str, tuple[str, ...]] = LEADS,
) -> list[dict[str, Any]]:
    import torch

    longest = max(sum(map(len, context["segments"])) for context in contexts) // BLOCK_SIZE
    pages = [torch.randn((longest + 1, kv_heads, BLOCK_SIZE, 2 * head_dim), dtype=dtype, device=device) for _ in range(ops.num_layers)]
    rows = []
    for repeat in range(repeats + 1):
        for index, context in enumerate(contexts):
            tokens = sum(map(len, context["segments"])) // BLOCK_SIZE * BLOCK_SIZE
            slots = torch.arange(BLOCK_SIZE, BLOCK_SIZE + tokens, device=device)
            for lead, parts in leads.items():
                for staged in (False, True):
                    clock = Clock(synchronize)
                    with applied(parts, kernel), stage_clock(clock, ops) if staged else contextlib.nullcontext():
                        whole = Clock(synchronize)
                        selection = whole.timed("whole", recompute)(ops, pages, slots, context, device, scoring_layers)
                    # The first pass over the contexts warms the kernels and the allocator.
                    if repeat:
                        rows.append({
                            "context": index, "repeat": repeat, "lead": lead, "context_tokens": tokens, "recomputed_tokens": int(selection.positions.numel()),
                            **({"stages_s": clock.stages} if staged else {"whole_s": whole.stages["whole"]}),
                        })
    return rows


def ours(args: argparse.Namespace) -> dict[str, Any]:
    os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    import flashinfer
    import torch
    from vllm import LLM

    from vllm_kv_injection.selective_recompute import VLLMQwen3Ops
    from vllm_kv_injection.vllm_model_access import loaded_vllm_model

    llm = LLM(model=MODEL, revision=REVISION, tokenizer_revision=REVISION, dtype="bfloat16", max_model_len=4096, enforce_eager=True, gpu_memory_utilization=0.4)
    config, device = loaded_vllm_model().config, torch.device("cuda", 0)
    ops, contexts = VLLMQwen3Ops(loaded_vllm_model()), read_contexts(args.inputs)
    shared = {"device": device, "dtype": torch.bfloat16, "kv_heads": config.num_key_value_heads, "head_dim": config.head_dim, "kernel": flashinfer.single_prefill_with_kv_cache, "leads": VARIANTS[args.variants]}
    agrees = agreement(ops, contexts, **shared)
    print("agreement with today's code:", json.dumps(agrees), flush=True)
    rows = measure_ours(ops, contexts, **shared, synchronize=lambda: torch.cuda.synchronize(device), repeats=args.repeats)
    del llm
    return {"rows": rows, "agreement": agrees, "torch": torch.__version__, "flashinfer": flashinfer.__version__}


def authors(args: argparse.Namespace) -> dict[str, Any]:
    """The authors' code on the same contexts, called as ``upstream_reference.py`` calls it."""

    os.environ["INFOFLOW_NO_SINK"] = "1"
    sys.path[:0] = [args.upstream_llm_dir, str(Path(args.upstream_llm_dir) / "scripts")]
    import torch
    from models.qwen.kv_cache import ImportanceScorer
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import inference_with_recompute_kv as driver

    spec = importlib.util.spec_from_file_location("upstream_reference", args.segment_tokenizer)
    assert spec is not None and spec.loader is not None
    reference = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reference)
    device = torch.device("cuda")
    tokenizer = reference.SegmentTokenizer(AutoTokenizer.from_pretrained(args.model_dir))
    model = AutoModelForCausalLM.from_pretrained(args.model_dir, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2").to(device).eval()
    parts, config = driver.get_model_components("qwen3-4b-instruct", device, model, tokenizer), model.config
    scorer = ImportanceScorer(model, method="norm", layer_indices=list(SCORING_LAYERS), num_heads=config.num_attention_heads, num_kv_heads=config.num_key_value_heads)
    rows = []
    for repeat in range(args.repeats + 1):
        for index, context in enumerate(read_contexts(args.inputs)):
            names = [f"segment-{position}" for position in range(len(context["segments"]))]
            tokenizer.segments = dict(zip(names, context["segments"], strict=True))
            cached = parts["extractor"].extract_with_rope_correction("\n\n".join(names), default_split=True, batch_size=1)
            question = torch.tensor([context["question"]], device=device)
            clock = Clock(torch.cuda.synchronize)

            def choose(cached: Any = cached, question: Any = question) -> Any:
                return scorer.select_positions(scorer.compute(kv_data=cached, query_input_ids=question), ratio=RATIO, exclude_first_tokens=cached.chunk_lens[0])

            positions = clock.timed("select", choose)()
            clock.timed("recompute", parts["recomputer"].recompute)(cached, positions)
            if repeat:
                rows.append({
                    "context": index, "repeat": repeat, "context_tokens": sum(cached.chunk_lens), "recomputed_tokens": len(positions),
                    "whole_s": sum(clock.stages.values()), "stages_s": clock.stages,
                })
            del cached
            torch.cuda.empty_cache()
    return {"rows": rows, "torch": torch.__version__}


def summarize(record: dict[str, Any]) -> dict[str, Any]:
    """Median seconds over contexts and repeats."""

    def median(rows: Sequence[dict[str, Any]], key: str) -> float:
        return round(statistics.median(row[key] for row in rows), 6)

    mine = record["ours"]["rows"]
    out: dict[str, Any] = {"authors_whole_s": median(record["authors"]["rows"], "whole_s"), "ours_whole_s": {}, "ours_stages_s": {}}
    for lead in dict.fromkeys(row["lead"] for row in mine):
        out["ours_whole_s"][lead] = median([row for row in mine if row["lead"] == lead and "whole_s" in row], "whole_s")
        staged = [row["stages_s"] for row in mine if row["lead"] == lead and "stages_s" in row]
        out["ours_stages_s"][lead] = {stage: median(staged, stage) for stage in staged[0]}
    return out


def fetch(spec: str, local: Path) -> Path:
    """Copy ``PATH=SHA256`` to local disk and check it."""

    source, _, digest = spec.rpartition("=")
    target = local / "inputs" / digest / Path(source).name
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)
    if sha256_file(target) != digest:
        raise SystemExit(f"{source} differs from its pinned SHA-256")
    return target


def job(args: argparse.Namespace) -> None:
    stop = args.output_dir / "STOP"
    if stop.exists():
        raise SystemExit(f"{args.run_label} not started: {stop.read_text(encoding='utf-8').strip()}")
    # Databricks Runtime 18 sets this, and OpenCV's bundled OpenSSL then aborts.
    if os.environ.get("OPENSSL_FORCE_FIPS_MODE") == "0":
        del os.environ["OPENSSL_FORCE_FIPS_MODE"]
    local = args.local_root / args.run_label
    local.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        wheel, script, contexts, reference = (fetch(spec, local) for spec in (args.wheel, args.script, args.inputs_spec, args.segment_tokenizer))
        record: dict[str, Any] = {"record_type": RECORD_TYPE, "inputs_sha256": sha256_file(contexts), "repeats": args.repeats, "variants": args.variants}
        record["authors"] = run_authors(args, local, script, contexts, reference)
        record["ours"] = run_ours(args, local, wheel, script, contexts)
        record["gpu"] = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip()
        record["summary"] = summarize(record)
        (args.output_dir / "recompute-profile.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(record["summary"], indent=1), flush=True)
    except BaseException as error:
        stop.write_text(f"{args.run_label} failed: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
    finally:
        for log in local.glob("*.log"):
            shutil.copyfile(log, args.output_dir / log.name)


def run_logged(command: Sequence[str], env: dict[str, str], log: Path) -> None:
    with log.open("a", encoding="utf-8") as handle:
        subprocess.run(list(command), env=env, stdout=handle, stderr=subprocess.STDOUT, check=True)


def run_authors(args: argparse.Namespace, local: Path, script: Path, contexts: Path, reference: Path) -> dict[str, Any]:
    """Build the reproduction's environment with its own driver, then run ``authors`` in it."""

    path = fetch(args.upstream_driver, local)
    spec = importlib.util.spec_from_file_location("infoflow_job", path)
    assert spec is not None and spec.loader is not None
    driver = importlib.util.module_from_spec(spec)
    sys.modules["infoflow_job"] = driver
    spec.loader.exec_module(driver)
    root = local / "infoflow"
    kept, sys.argv = sys.argv, [
        "infoflow_job.py", "--steps", "setup", "--run-label", f"{args.run_label}-setup", "--output-dir", str(args.output_dir / "setup"), "--local-root", str(root), *json.loads(args.upstream_args_json),
    ]
    try:
        driver.main()
    finally:
        sys.argv = kept
    output = local / "authors.json"
    run_logged(
        [str(root / "venv" / "bin" / "python"), str(script), "authors", "--upstream-llm-dir", str(root / "upstream-4b" / "llm"), "--model-dir", str(root / "models" / "qwen3-4b-instruct-2507"),
         "--segment-tokenizer", str(reference), "--inputs", str(contexts), "--repeats", str(args.repeats), "--output", str(output)],
        driver.child_env(os.environ, root, {"INFOFLOW_NO_SINK": "1", "INFOFLOW_NO_THINK": "1"}), local / "authors.log",
    )
    return json.loads(output.read_text(encoding="utf-8"))


def run_ours(args: argparse.Namespace, local: Path, wheel: Path, script: Path, contexts: Path) -> dict[str, Any]:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--quiet", str(wheel)])
    os.environ["DOCUMENT_KV_PACKAGE_INSTALL_SPEC"] = str(wheel)
    from document_kv_cache import vllm_smoke

    config = vllm_smoke.VLLMSmokeBenchmarkConfig(benchmark_id=args.run_label, output_dir=local / "env", local_root=local)
    vllm_smoke.create_venv(config.venv_dir)
    vllm_smoke.install_vllm(config.venv_python)
    vllm_smoke.install_document_kv_package(config.venv_python, str(wheel))
    output = local / "ours.json"
    run_logged([str(config.venv_python), str(script), "ours", "--inputs", str(contexts), "--repeats", str(args.repeats), "--variants", args.variants, "--output", str(output)], vllm_smoke.server_env(config), local / "ours.log")
    return json.loads(output.read_text(encoding="utf-8"))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function in (("ours", ours), ("authors", authors)):
        command = commands.add_parser(name)
        command.set_defaults(measure=function)
        command.add_argument("--inputs", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        command.add_argument("--repeats", type=int, default=3)
        if name == "ours":
            command.add_argument("--variants", choices=sorted(VARIANTS), default="first")
        if name == "authors":
            command.add_argument("--upstream-llm-dir", required=True)
            command.add_argument("--model-dir", required=True)
            command.add_argument("--segment-tokenizer", required=True, help="upstream_reference.py, for its SegmentTokenizer")
    node = commands.add_parser("job")
    for flag in ("--run-label", "--wheel", "--script", "--upstream-driver", "--upstream-args-json", "--segment-tokenizer"):
        node.add_argument(flag, required=True)
    node.add_argument("--inputs", dest="inputs_spec", required=True)
    node.add_argument("--output-dir", required=True, type=Path)
    node.add_argument("--local-root", default="/local_disk0/faster-recompute", type=Path)
    node.add_argument("--repeats", type=int, default=3)
    node.add_argument("--variants", choices=sorted(VARIANTS), default="first")
    args = parser.parse_args(argv)
    if args.command == "job":
        job(args)
        return 0
    args.output.write_text(json.dumps(args.measure(args)) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    # Databricks runs this file under IPython, which reports SystemExit(0) as a failure.
    exit_code = main()
    if exit_code:
        raise SystemExit(exit_code)
