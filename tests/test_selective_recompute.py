"""CPU tests of selective recomputation on a tiny Qwen3-shaped decoder: the algorithms, then the vLLM provider."""

from __future__ import annotations

import json
import math
import pickle
import sys
from dataclasses import replace
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from document_kv_cache import selective_recompute as sr_contract
from document_kv_cache.artifact_identity import ADAPTER_KIND_READER_LORA, AdapterIdentity, method_config_digest
from document_kv_cache.attuner import AttunerChunkGenerator
from document_kv_cache.benchmark_handoff_derivation import VANILLA_PAYLOAD_METHODS, derive_benchmark_handoffs
from document_kv_cache.benchmark_handoffs import (
    benchmark_handoff_manifest_from_record,
    benchmark_handoff_manifest_to_record,
    enrich_benchmark_records_with_handoffs,
    generate_benchmark_handoff_bundles,
)
from document_kv_cache.benchmark_runner import load_benchmark_jsonl
from document_kv_cache.benchmarks import build_prefill_prompt
from document_kv_cache.engine_adapters import ServingBackend, read_engine_adapter_request_json
from document_kv_cache.engine_protocol import KVKeyPositionEncoding, KVLayout, KVStorageLayout, PayloadChunkChecksum
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.selective_recompute import (
    INFOFLOW_KV_SELECTION,
    SelectiveRecomputeChunkGenerator,
    selective_recompute_method_config,
)
from document_kv_cache.transformers_generator import TransformersKVChunkGenerator
from vllm_kv_injection import selective_recompute as sr
from vllm_kv_injection import vllm_model_access
from vllm_kv_injection.cold_load import build_cold_load_sidecar
from vllm_kv_injection.vllm_dynamic_connector import DocumentKVConnector
from vllm_kv_injection.vllm_native_provider import (
    DOCUMENT_KV_HANDOFF_JSON_PARAM,
    DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM,
    DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM,
    DOCUMENT_KV_RECOMPUTE_RECORD_TYPE,
    DocumentKVNativeProvider,
)

torch = pytest.importorskip("torch")

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, LAYERS, VOCAB = 24, 4, 2, 8, 5, 61
THETA = 10_000.0
SEGMENTS = (9, 14, 11)
SCORING = (2, 3)


class TinyDecoder:
    """Pre-norm decoder with QK norm, grouped KV heads, and heads wider than its hidden size, as Qwen3-4B has."""

    num_layers, rope_theta, rotary_dim = LAYERS, THETA, HEAD_DIM

    def __init__(self, dtype=torch.float64) -> None:
        generator = torch.Generator().manual_seed(7)

        def weight(*shape: int):
            return (torch.randn(*shape, generator=generator, dtype=torch.float64) / math.sqrt(shape[0])).to(dtype)

        self.embedding = weight(VOCAB, HIDDEN) * 6
        self.layers = [
            {"q": weight(HIDDEN, HEADS * HEAD_DIM), "k": weight(HIDDEN, KV_HEADS * HEAD_DIM), "v": weight(HIDDEN, KV_HEADS * HEAD_DIM),
             "o": weight(HEADS * HEAD_DIM, HIDDEN), "up": weight(HIDDEN, 40), "gate": weight(HIDDEN, 40), "down": weight(40, HIDDEN)}
            for _ in range(LAYERS)
        ]

    @staticmethod
    def norm(value):
        return value / value.square().mean(-1, keepdim=True).add(1e-6).sqrt()

    def embed(self, token_ids):
        return self.embedding[token_ids]

    def project(self, layer, hidden):
        weights, normed = self.layers[layer], self.norm(hidden)
        query, key, value = ((normed @ weights[name]).unflatten(-1, (-1, HEAD_DIM)) for name in "qkv")
        return self.norm(query), self.norm(key), value

    def finish(self, layer, hidden, attention):
        weights = self.layers[layer]
        hidden = hidden + attention @ weights["o"]
        normed = self.norm(hidden)
        return hidden + (torch.nn.functional.silu(normed @ weights["gate"]) * (normed @ weights["up"])) @ weights["down"]


class ListCache:
    def __init__(self, layers) -> None:
        self.layers = [(key.clone(), value.clone()) for key, value in layers]
        self.token_count = int(self.layers[0][0].shape[0])
        self.written: list[tuple[int, tuple[int, ...]]] = []

    def read(self, layer):
        return self.layers[layer]

    def write(self, layer, positions, keys, values):
        self.written.append((layer, tuple(positions.tolist())))
        self.layers[layer][0][positions], self.layers[layer][1][positions] = keys, values


def rotate(values, positions):
    """RoPE written out per pair, independent of Cachet's helper."""

    out = values.clone()
    for pair in range(HEAD_DIM // 2):
        angles = (positions.double() / THETA ** (2 * pair / HEAD_DIM))[:, None]
        a, b = values[..., pair], values[..., pair + HEAD_DIM // 2]
        out[..., pair] = a * angles.cos() - b * angles.sin()
        out[..., pair + HEAD_DIM // 2] = b * angles.cos() + a * angles.sin()
    return out


def attend_one(query, keys, values):
    """One token's attention over the keys it can see, head by head."""

    heads = []
    for head in range(HEADS):
        kv_head = head // (HEADS // KV_HEADS)
        weights = torch.softmax(keys[:, kv_head] @ query[head] / math.sqrt(HEAD_DIM), dim=0)
        heads.append(weights @ values[:, kv_head])
    return torch.cat(heads)


def prefill(decoder, token_ids, *, start: int = 0):
    """Every token computed with all earlier ones in view: each layer's rotated keys and values, and queries."""

    positions = torch.arange(start, start + len(token_ids))
    hidden, layers, queries = decoder.embed(token_ids), [], []
    for layer in range(LAYERS):
        query, key, value = decoder.project(layer, hidden)
        query, key = rotate(query, positions), rotate(key, positions)
        layers.append((key, value))
        queries.append(query)
        attention = torch.stack([attend_one(query[i], key[: i + 1], value[: i + 1]) for i in range(len(token_ids))])
        hidden = decoder.finish(layer, hidden, attention)
    return layers, queries


def vanilla_cache(decoder, token_ids, segments=SEGMENTS) -> ListCache:
    """Each segment computed alone at its true positions, as Vanilla KV injects it."""

    parts, start = [], 0
    for length in segments:
        parts.append(prefill(decoder, token_ids[start : start + length], start=start)[0])
        start += length
    return ListCache([tuple(torch.cat([part[layer][kind] for part in parts]) for kind in range(2)) for layer in range(LAYERS)])


def reference_recompute(decoder, cache, token_ids, positions, *, first_layer=0, hidden=None):
    """Selected tokens recomputed one at a time over the fused cache."""

    states = {p: decoder.embed(token_ids[p : p + 1]) if hidden is None else hidden[i : i + 1] for i, p in enumerate(positions)}
    for layer in range(first_layer, LAYERS):
        keys, values = cache.layers[layer]
        queries = {}
        for p in positions:
            query, key, value = decoder.project(layer, states[p])
            at = torch.tensor([p])
            queries[p] = rotate(query, at)[0]
            keys[p], values[p] = rotate(key, at)[0], value[0]
        for p in positions:
            states[p] = decoder.finish(layer, states[p], attend_one(queries[p], keys[: p + 1], values[: p + 1])[None])


def infoflow(decoder, cache, tokens, question, *, first_segment_tokens=SEGMENTS[0], ratio, scoring_layers=SCORING):
    """Select and recompute as the handlers do; returns the recomputed positions and the selection."""

    context = sr.RecomputeContext(decoder, cache, tokens, question, first_segment_tokens)
    selection = sr.select_infoflow(context, ratio=ratio, scoring_layers=scoring_layers)
    assert cache.written == []
    sr.recompute_selection(decoder, cache, selection)
    return tuple(selection.positions.tolist()), selection


def cacheblend(decoder, cache, tokens, *, ratio):
    selection = sr.select_cacheblend(sr.RecomputeContext(decoder, cache, tokens, None, SEGMENTS[0]), ratio=ratio)
    assert cache.written == []
    sr.recompute_selection(decoder, cache, selection)
    return tuple(selection.positions.tolist())


def assert_same_cache(actual, expected, *, atol: float = 1e-5) -> None:
    for layer, (pair, reference) in enumerate(zip(actual.layers, expected, strict=True)):
        for name, left, right in zip("kv", pair, reference, strict=True):
            assert torch.allclose(left, right, atol=atol, rtol=0), (layer, name, float((left - right).abs().max()))


@pytest.fixture
def decoder():
    return TinyDecoder()


@pytest.fixture
def tokens():
    return torch.randint(0, VOCAB, (sum(SEGMENTS),), generator=torch.Generator().manual_seed(3))


@pytest.fixture
def question():
    return torch.tensor([5, 41, 17, 2])


def test_recomputing_every_token_reproduces_full_prefill(decoder, tokens):
    full, _ = prefill(decoder, tokens)
    vanilla = vanilla_cache(decoder, tokens)
    assert any(not torch.allclose(vanilla.layers[layer][0], full[layer][0], atol=1e-3) for layer in range(1, LAYERS))

    everything = vanilla_cache(decoder, tokens)
    every = sr.TokenSelection(torch.arange(len(tokens)), decoder.embed(tokens), 0, len(tokens), len(tokens))
    sr.recompute_selection(decoder, everything, every)
    assert_same_cache(everything, full)

    blended = vanilla_cache(decoder, tokens)
    assert len(cacheblend(decoder, blended, tokens, ratio=1.0)) == len(tokens)
    assert_same_cache(blended, full)


def test_infoflow_matches_a_token_by_token_reference_and_leaves_other_tokens_alone(decoder, tokens, question):
    original, cache, reference = (vanilla_cache(decoder, tokens) for _ in range(3))

    recomputed, selection = infoflow(decoder, cache, tokens, question, ratio=0.3)

    assert len(recomputed) == int(len(tokens) * 0.3)
    assert recomputed == tuple(sorted(set(recomputed))) and min(recomputed) >= SEGMENTS[0]
    assert (selection.context_tokens, selection.eligible_tokens) == (sum(SEGMENTS), sum(SEGMENTS[1:]))
    reference_recompute(decoder, reference, tokens, recomputed)
    assert_same_cache(cache, reference.layers)
    untouched = [p for p in range(len(tokens)) if p not in recomputed]
    for layer in range(LAYERS):
        assert torch.equal(cache.layers[layer][0][untouched], original.layers[layer][0][untouched])
        assert torch.equal(cache.layers[layer][1][untouched], original.layers[layer][1][untouched])
    assert cache.written == [(layer, recomputed) for layer in range(LAYERS)]
    assert infoflow(decoder, vanilla_cache(decoder, tokens), tokens, question, ratio=0.3)[0] == recomputed


def test_infoflow_scores_are_the_questions_attention_over_the_cached_context(decoder, tokens, question):
    cache = vanilla_cache(decoder, tokens)
    context, length = len(tokens), len(question)
    positions = torch.arange(context, context + length)
    hidden, expected = decoder.embed(question), torch.zeros(context, dtype=torch.float64)
    for layer in range(max(SCORING) + 1):
        query, key, value = decoder.project(layer, hidden)
        query = rotate(query, positions)
        keys = torch.cat((cache.layers[layer][0], rotate(key, positions)))
        values = torch.cat((cache.layers[layer][1], value))
        if layer in SCORING:
            for token in range(context):
                per_question = []
                for q in range(length):
                    heads = [torch.softmax(keys[:, h // 2] @ query[q, h] / math.sqrt(HEAD_DIM), dim=0)[token] for h in range(HEADS)]
                    per_question.append(sum(heads) / HEADS)
                expected[token] += math.sqrt(sum(float(value) ** 2 for value in per_question)) / len(SCORING)
        attention = torch.stack([attend_one(query[i], keys[: context + i + 1], values[: context + i + 1]) for i in range(length)])
        hidden = decoder.finish(layer, hidden, attention)

    scores = sr.infoflow_scores(decoder, cache, question, SCORING)

    assert torch.allclose(scores.double(), expected, atol=1e-6, rtol=0)
    assert cache.written == []


def test_cacheblend_selects_by_layer_one_key_change_and_matches_the_reference(decoder, tokens):
    original, cache, reference = (vanilla_cache(decoder, tokens) for _ in range(3))
    full, _ = prefill(decoder, tokens)
    change = (full[1][0] - original.layers[1][0]).square().sum(dim=(1, 2))
    count = int(len(tokens) * 0.2)

    recomputed = cacheblend(decoder, cache, tokens, ratio=0.2)

    assert set(recomputed) == set(torch.topk(change, count).indices.tolist())
    assert min(recomputed) >= SEGMENTS[0]
    query, key, value = decoder.project(0, decoder.embed(tokens))
    every = torch.arange(len(tokens))
    query, key = rotate(query, every), rotate(key, every)
    first = decoder.finish(0, decoder.embed(tokens), torch.stack([attend_one(query[i], key[: i + 1], value[: i + 1]) for i in range(len(tokens))]))
    reference_recompute(decoder, reference, tokens, recomputed, first_layer=1, hidden=first[list(recomputed)])
    assert_same_cache(cache, reference.layers)
    assert cache.written == [(layer, recomputed) for layer in range(1, LAYERS)]
    assert torch.equal(cache.layers[0][0], original.layers[0][0])


def test_a_single_segment_is_already_exact(decoder, tokens, question):
    single = vanilla_cache(decoder, tokens, segments=(len(tokens),))
    before = [(key.clone(), value.clone()) for key, value in single.layers]

    recomputed, selection = infoflow(decoder, single, tokens, question, first_segment_tokens=len(tokens), ratio=0.15)
    assert recomputed == () and selection.eligible_tokens == 0
    assert single.written == []

    cacheblend(decoder, single, tokens, ratio=0.15)
    assert_same_cache(single, before)


def test_row_chunks_do_not_change_the_result(decoder, tokens, question, monkeypatch):
    whole, chunked = vanilla_cache(decoder, tokens), vanilla_cache(decoder, tokens)
    expected, _ = infoflow(decoder, whole, tokens, question, ratio=0.4)
    blended, blended_chunked = vanilla_cache(decoder, tokens), vanilla_cache(decoder, tokens)
    expected_blend = cacheblend(decoder, blended, tokens, ratio=0.4)

    for name, rows in (("ROW_CHUNK", 5), ("ATTENTION_ROW_CHUNK", 3), ("QUESTION_ROW_CHUNK", 1)):
        monkeypatch.setattr(sr, name, rows)

    assert infoflow(decoder, chunked, tokens, question, ratio=0.4)[0] == expected
    assert_same_cache(chunked, whole.layers)
    assert cacheblend(decoder, blended_chunked, tokens, ratio=0.4) == expected_blend
    assert_same_cache(blended_chunked, blended.layers)


def test_selection_count_and_order():
    assert sr.selection_count(100, 0.15, eligible_tokens=80) == 15
    assert sr.selection_count(3, 0.15, eligible_tokens=2) == 1
    assert sr.selection_count(100, 0.5, eligible_tokens=20) == 20
    assert sr.selection_count(100, 0.15, eligible_tokens=0) == 0
    for ratio in (0, 1.1, -0.1):
        with pytest.raises(ValueError, match="ratio"):
            sr.selection_count(10, ratio, eligible_tokens=10)
    scores = torch.tensor([9.0, 1.0, 3.0, 3.0, 2.0, 3.0])
    assert sr.select_highest(scores, 2, first_eligible=1).tolist() == [2, 3]
    with pytest.raises(ValueError, match="finite"):
        sr.select_highest(torch.tensor([1.0, float("nan")]), 1)


def test_triton_pages_read_and_write_only_the_requests_slots():
    block_size, blocks = 4, (5, 2, 7)
    pages = [torch.randn(9, KV_HEADS, block_size, 2 * HEAD_DIM, generator=torch.Generator().manual_seed(layer)) for layer in range(2)]
    slots = torch.tensor([block * block_size + offset for block in blocks for offset in range(block_size)][:10])
    cache, before = sr.TritonCachedKV(pages, slots, block_size=block_size), pages[1].clone()

    keys, values = cache.read(1)
    assert keys.shape == values.shape == (10, KV_HEADS, HEAD_DIM)
    assert torch.equal(keys[6], pages[1][2, :, 2, :HEAD_DIM]) and torch.equal(values[9], pages[1][7, :, 1, HEAD_DIM:])

    positions = torch.tensor([1, 6])
    cache.write(1, positions, torch.full((2, KV_HEADS, HEAD_DIM), 3.0, dtype=torch.float64), torch.full((2, KV_HEADS, HEAD_DIM), 4.0))
    changed = (pages[1] != before).nonzero()[:, (0, 2)].unique(dim=0).tolist()
    assert changed == [[2, 2], [5, 1]]
    assert (pages[1][2, :, 2, :HEAD_DIM] == 3).all() and (pages[1][5, :, 1, HEAD_DIM:] == 4).all()


@pytest.mark.parametrize(
    ("change", "message"),
    (
        ({"question": None}, "question token"),
        ({"tokens": torch.zeros(3, dtype=torch.long)}, "cached tokens"),
        ({"question": torch.zeros(0, dtype=torch.long)}, "question token"),
        ({"first_segment_tokens": 0}, "first_segment_tokens"),
        ({"scoring_layers": (3, 2)}, "scoring layers"),
        ({"scoring_layers": (LAYERS,)}, "scoring layers"),
    ),
)
def test_infoflow_rejects_malformed_requests_before_writing(decoder, tokens, question, change, message):
    cache = vanilla_cache(decoder, tokens)
    with pytest.raises(ValueError, match=message):
        infoflow(decoder, cache, **{"tokens": tokens, "question": question, "ratio": 0.15, **change})
    assert cache.written == []


def test_vllm_ops_refuse_models_they_do_not_support():
    class LlamaForCausalLM:
        pass

    with pytest.raises(ValueError, match="Qwen3ForCausalLM"):
        sr.VLLMQwen3Ops(LlamaForCausalLM())


INFOFLOW, CACHEBLEND = CacheGenerationMethod.INFOFLOW_KV, CacheGenerationMethod.CACHEBLEND
VANILLA, ATTUNER = CacheGenerationMethod.VANILLA_PREFILL, CacheGenerationMethod.ATTUNER
SELECTIVE = (INFOFLOW, CACHEBLEND)
HIGHER_RATIOS = {method: ratio for method, ratio in sr_contract.INFOFLOW_KV_RATIOS.items() if method != INFOFLOW}
BLOCK_SIZE = 16


class CharTokenizer:
    def ids(self, text: str) -> list[int]:
        return [ord(character) % (VOCAB - 1) + 1 for character in text]

    def __call__(self, text: str, *, return_tensors: str, add_special_tokens: bool):
        ids = self.ids(text)
        return {"input_ids": torch.tensor([ids]), "attention_mask": torch.ones((1, len(ids)), dtype=torch.long)}

    def decode(self, ids, **_kwargs) -> str:
        return "?" * len(ids)


@pytest.fixture
def served_decoder():
    return TinyDecoder(torch.float32)


@pytest.fixture
def hf_model(served_decoder, monkeypatch):
    """The same decoder behind the Transformers interface that Cachet's artifact generator reads."""

    module = ModuleType("tests_selective_recompute_fake_qwen")
    module.apply_rotary_pos_emb = lambda query, key, positions: tuple(
        rotate(part[0].transpose(0, 1), positions).transpose(0, 1)[None] for part in (query, key)
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)

    class QwenLikeModel:
        config = SimpleNamespace(rope_theta=THETA, head_dim=HEAD_DIM)

        def parameters(self):
            return iter([served_decoder.embedding])

        def __call__(self, *, input_ids, **_kwargs):
            hidden, layers = served_decoder.embed(input_ids[0]), []
            positions = torch.arange(len(hidden))
            for layer in range(LAYERS):
                query, key, value = (part.transpose(0, 1)[None] for part in served_decoder.project(layer, hidden))
                query, key = module.apply_rotary_pos_emb(query, key, positions)
                layers.append((key, value))
                query, key, value = (part[0].transpose(0, 1) for part in (query, key, value))
                hidden = served_decoder.finish(layer, hidden, sr.cached_attention(query, key, value, positions))
            return SimpleNamespace(past_key_values=tuple(layers))

    QwenLikeModel.__module__ = module.__name__
    return QwenLikeModel()


@pytest.fixture(autouse=True)
def tiny_scoring_layers(monkeypatch):
    monkeypatch.setattr(sr, "INFOFLOW_KV_SELECTION", {**INFOFLOW_KV_SELECTION, "scoring_layers": SCORING})


def _layout() -> KVLayout:
    stride = HEAD_DIM * 4
    return KVLayout(
        model_id="tiny-model", lora_id="base", layout_version="tiny-v1", dtype="float32", num_layers=LAYERS,
        block_size=BLOCK_SIZE, bytes_per_token=LAYERS * KV_HEADS * stride * 2, num_query_heads=HEADS, num_kv_heads=KV_HEADS,
        head_size=HEAD_DIM, kv_stride_bytes=stride, shares_kv_storage=False, storage_layout=KVStorageLayout.SEPARATE_KEY_VALUE,
        payload_axis_order="token_major", pre_rope=True, rope_theta=THETA, rope_rotary_dim=HEAD_DIM,
        key_position_encoding=KVKeyPositionEncoding.PRE_ROPE,
    )


class _Blocks:
    def __init__(self, block_ids: list[int]) -> None:
        self.block_ids = block_ids

    def get_block_ids(self):
        return (self.block_ids,)


def _reader_adapter() -> AdapterIdentity:
    return AdapterIdentity(
        kind=ADAPTER_KIND_READER_LORA, adapter_sha256="a" * 64, source="test-adapter", train_config_sha256="b" * 64, rank=8, alpha=16.0,
        target_modules=("q_proj",), layers=tuple(range(LAYERS)), base_model_id="tiny-model", base_model_revision="rev", merged_checkpoint_sha256="c" * 64,
    )


def _generator(base, method):
    if method == VANILLA:
        return base
    return AttunerChunkGenerator(base, _reader_adapter()) if method == ATTUNER else SelectiveRecomputeChunkGenerator(base, method)


class Served:
    """One three-document request: its generated handoff, its vLLM request, and its KV pages."""

    def __init__(self, tmp_path, hf_model, method, *, query="Which document mentions the engine?", first_block=3, backend=ServingBackend.VLLM, example_id=""):
        tmp_path.mkdir(parents=True, exist_ok=True)
        base = TransformersKVChunkGenerator(model=hf_model, tokenizer=CharTokenizer(), layout=_layout(), model_id="tiny-model",
                                            model_revision="rev", pre_rope=True)
        documents = [{"document_id": f"doc-{i}", "title": f"Doc {i}", "text": f"Passage {i} about the engine."} for i in range(3)]
        record = {"dataset": "hotpotqa", "example_id": example_id or f"{method.value}-{first_block}", "query": query, "expected_answer": "Ada", "documents": documents}
        path = tmp_path / "hotpot.jsonl"
        path.write_text(json.dumps(record) + "\n", encoding="utf-8")
        result = generate_benchmark_handoff_bundles(
            path, output_dir=tmp_path / "bundles", layout=_layout(), backend=backend, cache_method=method,
            generator=_generator(base, method),
            segment_per_document=True, align_bytes=1, payload_chunk_checksums=backend == ServingBackend.VLLM,
        )
        self.identity = result.cache_generation.artifact_identity
        self.manifest, self.entry = result.manifest, result.manifest.entries[0]
        handoff = read_engine_adapter_request_json(self.entry.handoff_json, expected_backend=backend)
        self.handle, self.payload = handoff["handle"], Path(handoff["payload_source"]["uri"].removeprefix("file://"))
        lengths = [segment["token_count"] for segment in self.handle["segments"]]
        self.stored_tokens = sum(lengths)
        self.tokens = sum(lengths) // BLOCK_SIZE * BLOCK_SIZE
        self.segments = (*lengths[:-1], self.tokens - sum(lengths[:-1]))
        assert min(self.segments) > 0
        self.question_ids = CharTokenizer().ids(query)
        prompt = CharTokenizer().ids(build_prefill_prompt(load_benchmark_jsonl(path)[0]))
        self.request = SimpleNamespace(
            request_id=self.entry.request_id, num_tokens=len(prompt), prompt_token_ids=prompt,
            kv_transfer_params={**self.entry.kv_transfer_params(), DOCUMENT_KV_PROMPT_TEXT_MODE_PARAM: "logical"},
        )
        self.block_ids = list(range(first_block, first_block + self.tokens // BLOCK_SIZE))[::-1]
        self.slots = torch.tensor([block * BLOCK_SIZE + offset for block in self.block_ids for offset in range(BLOCK_SIZE)])

    def cached(self, pages) -> ListCache:
        """What the pages hold for this request, by context position."""

        triton = sr.TritonCachedKV(list(pages.values()), self.slots, block_size=BLOCK_SIZE)
        return ListCache([triton.read(layer) for layer in range(LAYERS)])

    def reference(self, decoder, method) -> tuple[tuple[int, ...], ListCache, ListCache]:
        """Vanilla KV's cache for this request, and the same cache after the method's own recomputation."""

        ids = torch.tensor(self.request.prompt_token_ids[: self.tokens])
        vanilla, recomputed = (vanilla_cache(decoder, ids, self.segments) for _ in range(2))
        if method in sr_contract.INFOFLOW_KV_RATIOS:
            ratio = sr_contract.INFOFLOW_KV_RATIOS[method]
            positions, _ = infoflow(decoder, recomputed, ids, torch.tensor(self.question_ids), first_segment_tokens=self.segments[0], ratio=ratio)
        else:
            positions = cacheblend(decoder, recomputed, ids, ratio=0.15)
        return positions, vanilla, recomputed


def prepare_cold_load(served: Served) -> None:
    """Write the sidecar and layer-major copy that the parallel and layerwise loaders read."""

    checksum = PayloadChunkChecksum.from_record(served.handle["payload_chunk_checksum"])
    build_cold_load_sidecar(served.payload, total_tokens=served.stored_tokens, num_layers=LAYERS,
                            bytes_per_token=_layout().bytes_per_token, expected_chunk_checksum=checksum)


def new_pages():
    return {f"model.layers.{index}.self_attn.attn": torch.zeros((256, KV_HEADS, BLOCK_SIZE, 2 * HEAD_DIM)) for index in range(LAYERS)}


def provider_for(decoder, tmp_path, **options) -> DocumentKVNativeProvider:
    return DocumentKVNativeProvider(decoder_ops=decoder, telemetry_jsonl=str(tmp_path / "telemetry.jsonl"), **options)


def schedule(connector, *requests: Served):
    """The scheduler's half of one step: match, allocate, and hand the workers their metadata."""

    for served in requests:
        assert connector.get_num_new_matched_tokens(served.request, 0) == (served.tokens, False)
        connector.update_state_after_alloc(served.request, _Blocks(served.block_ids), served.tokens)
    return connector.build_connector_meta(
        SimpleNamespace(
            scheduled_new_reqs=[SimpleNamespace(req_id=served.request.request_id, block_ids=(served.block_ids,)) for served in requests],
            scheduled_cached_reqs=SimpleNamespace(req_ids=[], new_block_ids=[]),
        )
    )


def run_step(connector, pages, metadata) -> None:
    connector.register_kv_caches(pages)
    connector.bind_connector_metadata(metadata)
    connector.start_load_kv(SimpleNamespace())
    for layer_name in pages:
        connector.wait_for_layer_load(layer_name)
    connector.wait_for_save()
    connector.clear_connector_metadata()


def telemetry(tmp_path) -> list[dict]:
    return [json.loads(line) for line in (tmp_path / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()]


def recompute_records(tmp_path) -> list[dict]:
    return [record for record in telemetry(tmp_path) if record.get("record_type") == DOCUMENT_KV_RECOMPUTE_RECORD_TYPE]


def load_records(tmp_path) -> list[dict]:
    return [record for record in telemetry(tmp_path) if record.get("event") == "load_request"]


def test_selective_methods_store_vanilla_bytes_under_their_own_identity(tmp_path, hf_model):
    vanilla = Served(tmp_path / "vanilla", hf_model, VANILLA)
    identities = {vanilla.identity.artifact_id}
    for method in SELECTIVE:
        served = Served(tmp_path / method.value, hf_model, method)
        assert served.payload.read_bytes() == vanilla.payload.read_bytes()
        assert served.identity.method_id == method.value
        assert served.identity.method_config_digest == method_config_digest(selective_recompute_method_config(method))
        identities.add(served.identity.artifact_id)
    assert len(identities) == 3


@pytest.mark.parametrize("method", VANILLA_PAYLOAD_METHODS)
def test_derived_handoffs_equal_the_methods_own(tmp_path, hf_model, method):
    vanilla, own = (Served(tmp_path / name, hf_model, m, example_id="same") for name, m in (("vanilla", VANILLA), ("own", method)))

    derived, identity = derive_benchmark_handoffs(
        vanilla.manifest, cache_method=method, output_dir=tmp_path / "derived",
        adapter_identity=_reader_adapter() if method == ATTUNER else None,
        question_token_ids=(lambda dataset, example_id: vanilla.question_ids) if method in sr_contract.INFOFLOW_KV_RATIOS else None,
    )

    (entry,) = derived.entries
    assert identity == own.identity
    assert entry == replace(own.entry, handoff_json=entry.handoff_json, payload_uri=vanilla.entry.payload_uri)
    mine, theirs = (read_engine_adapter_request_json(path) for path in (entry.handoff_json, own.entry.handoff_json))
    assert mine.pop("payload_source")["uri"] == str(vanilla.payload) and theirs.pop("payload_source")["uri"] == str(own.payload)
    assert mine == theirs
    assert vanilla.payload.read_bytes() == own.payload.read_bytes()


def test_handoffs_are_derived_only_from_vanilla_and_with_what_the_method_needs(tmp_path, hf_model):
    vanilla, blend = (Served(tmp_path / m.value, hf_model, m) for m in (VANILLA, CACHEBLEND))
    for manifest, method, options, message in (
        (vanilla.manifest, "kv_packet", {}, "does not store Vanilla KV's payloads"),
        (vanilla.manifest, ATTUNER, {}, "need an adapter identity"),
        (vanilla.manifest, CACHEBLEND, {"adapter_identity": _reader_adapter()}, "take no adapter identity"),
        (vanilla.manifest, INFOFLOW, {}, "need each example's question tokens"),
        (blend.manifest, CACHEBLEND, {}, "is a cacheblend handoff, not Vanilla KV's"),
    ):
        with pytest.raises(ValueError, match=message):
            derive_benchmark_handoffs(manifest, cache_method=method, output_dir=tmp_path / "out", **options)
    assert not (tmp_path / "out").exists()


def test_each_infoflow_ratio_is_a_method_of_its_own():
    published = sr_contract.INFOFLOW_KV_TOKEN_SELECTORS[INFOFLOW]
    assert published == sr_contract.INFOFLOW_KV_TOKEN_SELECTOR
    assert sr_contract.infoflow_kv_selection(INFOFLOW) == dict(INFOFLOW_KV_SELECTION)
    digests = {method: method_config_digest(selective_recompute_method_config(method)) for method in sr_contract.INFOFLOW_KV_RATIOS}
    assert len(set(digests.values())) == len(digests)
    assert len({(s.strategy_id, s.config_digest) for s in sr_contract.INFOFLOW_KV_TOKEN_SELECTORS.values()}) == len(digests)
    for method, ratio in sr_contract.INFOFLOW_KV_RATIOS.items():
        assert selective_recompute_method_config(method)["selection"]["ratio"] == ratio
        assert sr_contract.infoflow_kv_method(sr_contract.INFOFLOW_KV_TOKEN_SELECTORS[method]) == method
    with pytest.raises(ValueError, match="not one of InfoFlow KV's token selectors"):
        sr_contract.infoflow_kv_method(sr_contract.CACHEBLEND_TOKEN_SELECTOR)


def test_one_server_recomputes_each_ratios_own_share(tmp_path, hf_model, served_decoder):
    methods = (INFOFLOW, *HIGHER_RATIOS)
    requests = [Served(tmp_path / method.value, hf_model, method, first_block=3 + 40 * index) for index, method in enumerate(methods)]
    pages = new_pages()
    connector = provider_for(served_decoder, tmp_path)
    counts = []
    for method, served in zip(methods, requests, strict=True):
        run_step(connector, pages, schedule(connector, served))
        positions, _, expected = served.reference(served_decoder, method)
        counts.append(len(positions))
        assert_same_cache(served.cached(pages), expected.layers, atol=1e-4)
    assert counts == sorted(set(counts))
    records = recompute_records(tmp_path)
    assert [(record["cache_method"], record["recomputed_tokens"]) for record in records] == [
        (method.value, count) for method, count in zip(methods, counts, strict=True)
    ]


def test_only_infoflow_handoffs_name_the_question(tmp_path, hf_model):
    infoflow_kv, blend = (Served(tmp_path / method.value, hf_model, method) for method in SELECTIVE)
    params = infoflow_kv.entry.kv_transfer_params()

    assert params[DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM] == infoflow_kv.question_ids
    assert DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM not in blend.entry.kv_transfer_params()
    record = benchmark_handoff_manifest_to_record(infoflow_kv.manifest)
    assert benchmark_handoff_manifest_from_record(record) == infoflow_kv.manifest
    assert "question_token_ids" not in benchmark_handoff_manifest_to_record(blend.manifest)["entries"][0]
    with pytest.raises(ValueError, match="question_token_ids must be a list of token ids"):
        replace(infoflow_kv.entry, question_token_ids=(1, -1))
    row = json.loads((tmp_path / INFOFLOW.value / "hotpot.jsonl").read_text(encoding="utf-8"))
    (enriched,) = enrich_benchmark_records_with_handoffs([row], infoflow_kv.manifest)
    assert enriched["kv_transfer_params"][DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM] == infoflow_kv.question_ids
    enriched["kv_transfer_params"][DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM] = "text"
    (tmp_path / "bad.jsonl").write_text(json.dumps(enriched), encoding="utf-8")
    with pytest.raises(ValueError, match="non-empty list of token ids"):
        load_benchmark_jsonl(tmp_path / "bad.jsonl")


@pytest.mark.parametrize("strategy", ["serial", "parallel", "layerwise"])
@pytest.mark.parametrize("method", SELECTIVE)
def test_vllm_recomputes_the_selected_tokens_in_its_own_pages(tmp_path, hf_model, served_decoder, monkeypatch, method, strategy):
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", strategy)
    served, pages = Served(tmp_path, hf_model, method), new_pages()
    prepare_cold_load(served)
    connector = DocumentKVConnector(provider=provider_for(served_decoder, tmp_path))

    run_step(connector, pages, pickle.loads(pickle.dumps(schedule(connector, served))))

    positions, vanilla, expected = served.reference(served_decoder, method)
    actual = served.cached(pages)
    assert len(positions) == int(served.tokens * 0.15)
    assert_same_cache(actual, expected.layers, atol=1e-4)
    changed = max(float((after - before).abs().max()) for after, before in zip(expected.layers[-1], vanilla.layers[-1], strict=True))
    assert changed > 0.05
    (loaded,), (record,) = load_records(tmp_path), recompute_records(tmp_path)
    assert loaded["success"] is True and loaded.get("cold_load", {"strategy": "serial"})["strategy"] == strategy
    assert record["success"] is True and record["cache_method"] == method.value
    assert record["artifact_id"] == served.identity.artifact_id
    assert record["recomputed_positions"] == list(positions)
    assert (record["context_tokens"], record["recomputed_tokens"]) == (served.tokens, len(positions))


def test_one_step_recomputes_only_the_requests_that_ask_for_it(tmp_path, hf_model, served_decoder, monkeypatch):
    monkeypatch.setenv("DOCUMENT_KV_COLD_LOAD_STRATEGY", "layerwise")
    requests = {
        "first": Served(tmp_path / "a", hf_model, INFOFLOW, first_block=3),
        "vanilla": Served(tmp_path / "b", hf_model, VANILLA, first_block=80),
        "second": Served(tmp_path / "c", hf_model, INFOFLOW, first_block=160, query="Where was Ada born?"),
    }
    for served in requests.values():
        prepare_cold_load(served)
    connector, pages = DocumentKVConnector(provider=provider_for(served_decoder, tmp_path)), new_pages()

    run_step(connector, pages, schedule(connector, *requests.values()))

    for name in ("first", "second"):
        assert_same_cache(requests[name].cached(pages), requests[name].reference(served_decoder, INFOFLOW)[2].layers, atol=1e-4)
    assert_same_cache(requests["vanilla"].cached(pages), requests["vanilla"].reference(served_decoder, INFOFLOW)[1].layers, atol=1e-4)
    assert len(recompute_records(tmp_path)) == 2


def test_a_preempted_request_is_loaded_and_recomputed_again(tmp_path, hf_model, served_decoder):
    served, pages = Served(tmp_path, hf_model, INFOFLOW), new_pages()
    connector = DocumentKVConnector(provider=provider_for(served_decoder, tmp_path))
    run_step(connector, pages, schedule(connector, served))
    for page in pages.values():
        page.zero_()

    resumed = schedule(connector, served)
    run_step(connector, pages, resumed)

    assert resumed.reset_request_ids == (served.request.request_id,)
    assert_same_cache(served.cached(pages), served.reference(served_decoder, INFOFLOW)[2].layers, atol=1e-4)


def test_requests_that_cannot_be_recomputed_are_rejected_before_loading(tmp_path, hf_model, served_decoder, monkeypatch):
    served = Served(tmp_path, hf_model, INFOFLOW)
    with pytest.raises(ValueError, match="send each request its own cache salt"):
        provider_for(served_decoder, tmp_path).get_num_new_matched_tokens(served.request, BLOCK_SIZE)
    for value, message in ((None, "chooses tokens by the question"), ([], "non-empty list of token ids"), ([1, -2], "non-empty list of token ids")):
        params = {DOCUMENT_KV_HANDOFF_JSON_PARAM: served.entry.handoff_json}
        if value is not None:
            params[DOCUMENT_KV_QUESTION_TOKEN_IDS_PARAM] = value
        request = SimpleNamespace(**{**vars(served.request), "kv_transfer_params": params})
        with pytest.raises(ValueError, match=message):
            provider_for(served_decoder, tmp_path).get_num_new_matched_tokens(request, 0)
    monkeypatch.setenv("DOCUMENT_KV_PARTIAL_LOAD_FRACTION", "0.5")
    with pytest.raises(ValueError, match="DOCUMENT_KV_PARTIAL_LOAD_FRACTION=1"):
        provider_for(served_decoder, tmp_path).get_num_new_matched_tokens(served.request, 0)


def test_a_failed_recomputation_fails_the_load(tmp_path, hf_model, monkeypatch):
    monkeypatch.setattr(vllm_model_access, "_loaded_models", [])
    served, pages = Served(tmp_path, hf_model, CACHEBLEND), new_pages()
    provider = provider_for(None, tmp_path)
    connector = DocumentKVConnector(provider=provider)
    metadata = schedule(connector, served)

    with pytest.raises(RuntimeError, match="exactly one loaded vLLM model, found 0"):
        run_step(connector, pages, metadata)

    (record,) = recompute_records(tmp_path)
    assert (record["success"], record["error_type"], record["recomputed_tokens"]) == (False, "RuntimeError", 0)
    assert provider.get_block_ids_with_load_errors() == set(served.block_ids)


def test_sglang_refuses_selective_methods(tmp_path, hf_model):
    with pytest.raises(ValueError, match="token recompute policy 'selective'"):
        Served(tmp_path, hf_model, INFOFLOW, backend=ServingBackend.SGLANG)


def test_the_vllm_plugin_remembers_the_loaded_model(monkeypatch):
    class BaseModelLoader:
        def load_model(self, name, *, prefix=""):
            return SimpleModel(prefix + name)

    class SimpleModel:
        def __init__(self, name) -> None:
            self.name = name

    parts = ("vllm", "vllm.model_executor", "vllm.model_executor.model_loader", "vllm.model_executor.model_loader.base_loader")
    for name in parts:
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    sys.modules[parts[-1]].BaseModelLoader = BaseModelLoader
    monkeypatch.setattr(vllm_model_access, "_loaded_models", [])

    vllm_model_access.register()
    vllm_model_access.register()
    model = BaseModelLoader().load_model("qwen", prefix="tiny-")

    assert model.name == "tiny-qwen" and vllm_model_access.loaded_vllm_model() is model
    assert len(vllm_model_access._loaded_models) == 1
    draft = BaseModelLoader().load_model("draft")
    with pytest.raises(RuntimeError, match="found 2"):
        vllm_model_access.loaded_vllm_model()
    del draft
    assert vllm_model_access.loaded_vllm_model() is model
