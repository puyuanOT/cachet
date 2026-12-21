"""CPU tests of the selective-recompute algorithms on a tiny Qwen3-shaped decoder."""

from __future__ import annotations

import math

import pytest

from vllm_kv_injection import selective_recompute as sr

torch = pytest.importorskip("torch")

HIDDEN, HEADS, KV_HEADS, HEAD_DIM, LAYERS, VOCAB = 24, 4, 2, 8, 5, 61
THETA = 10_000.0
SEGMENTS = (9, 14, 11)
SCORING = (2, 3)


class TinyDecoder:
    """Pre-norm decoder with QK norm, grouped KV heads, and heads wider than its hidden size, as Qwen3-4B has."""

    num_layers, rope_theta, rotary_dim = LAYERS, THETA, HEAD_DIM

    def __init__(self) -> None:
        generator = torch.Generator().manual_seed(7)

        def weight(*shape: int):
            return torch.randn(*shape, generator=generator, dtype=torch.float64) / math.sqrt(shape[0])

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
    for row, position in enumerate(positions.tolist()):
        for pair in range(HEAD_DIM // 2):
            angle = position / THETA ** (2 * pair / HEAD_DIM)
            a, b = values[row, :, pair], values[row, :, pair + HEAD_DIM // 2]
            out[row, :, pair] = a * math.cos(angle) - b * math.sin(angle)
            out[row, :, pair + HEAD_DIM // 2] = b * math.cos(angle) + a * math.sin(angle)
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
    sr.recompute_selected(decoder, everything, torch.arange(len(tokens)), decoder.embed(tokens))
    assert_same_cache(everything, full)

    blended = vanilla_cache(decoder, tokens)
    outcome = sr.recompute_cacheblend(decoder, blended, tokens, ratio=1.0)
    assert len(outcome.positions) == len(tokens)
    assert_same_cache(blended, full)


def test_infoflow_matches_a_token_by_token_reference_and_leaves_other_tokens_alone(decoder, tokens, question):
    original, cache, reference = (vanilla_cache(decoder, tokens) for _ in range(3))

    outcome = sr.recompute_infoflow(decoder, cache, tokens, question, first_segment_tokens=SEGMENTS[0], ratio=0.3, scoring_layers=SCORING)

    assert len(outcome.positions) == int(len(tokens) * 0.3)
    assert outcome.positions == tuple(sorted(set(outcome.positions))) and min(outcome.positions) >= SEGMENTS[0]
    assert (outcome.context_tokens, outcome.eligible_tokens) == (sum(SEGMENTS), sum(SEGMENTS[1:]))
    reference_recompute(decoder, reference, tokens, outcome.positions)
    assert_same_cache(cache, reference.layers)
    untouched = [p for p in range(len(tokens)) if p not in outcome.positions]
    for layer in range(LAYERS):
        assert torch.equal(cache.layers[layer][0][untouched], original.layers[layer][0][untouched])
        assert torch.equal(cache.layers[layer][1][untouched], original.layers[layer][1][untouched])
    assert cache.written == [(layer, outcome.positions) for layer in range(LAYERS)]
    again = vanilla_cache(decoder, tokens)
    assert sr.recompute_infoflow(decoder, again, tokens, question, first_segment_tokens=SEGMENTS[0], ratio=0.3, scoring_layers=SCORING) == outcome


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

    outcome = sr.recompute_cacheblend(decoder, cache, tokens, ratio=0.2)

    assert set(outcome.positions) == set(torch.topk(change, count).indices.tolist())
    assert min(outcome.positions) >= SEGMENTS[0]
    query, key, value = decoder.project(0, decoder.embed(tokens))
    every = torch.arange(len(tokens))
    query, key = rotate(query, every), rotate(key, every)
    first = decoder.finish(0, decoder.embed(tokens), torch.stack([attend_one(query[i], key[: i + 1], value[: i + 1]) for i in range(len(tokens))]))
    reference_recompute(decoder, reference, tokens, outcome.positions, first_layer=1, hidden=first[list(outcome.positions)])
    assert_same_cache(cache, reference.layers)
    assert cache.written == [(layer, outcome.positions) for layer in range(1, LAYERS)]
    assert torch.equal(cache.layers[0][0], original.layers[0][0])


def test_a_single_segment_is_already_exact(decoder, tokens, question):
    single = vanilla_cache(decoder, tokens, segments=(len(tokens),))
    before = [(key.clone(), value.clone()) for key, value in single.layers]

    outcome = sr.recompute_infoflow(decoder, single, tokens, question, first_segment_tokens=len(tokens), ratio=0.15, scoring_layers=SCORING)
    assert outcome == sr.RecomputeOutcome((), len(tokens), 0)
    assert single.written == []

    sr.recompute_cacheblend(decoder, single, tokens, ratio=0.15)
    assert_same_cache(single, before)


def test_row_chunks_do_not_change_the_result(decoder, tokens, question, monkeypatch):
    whole, chunked = vanilla_cache(decoder, tokens), vanilla_cache(decoder, tokens)
    settings = {"first_segment_tokens": SEGMENTS[0], "ratio": 0.4, "scoring_layers": SCORING}
    expected = sr.recompute_infoflow(decoder, whole, tokens, question, **settings)
    blended, blended_chunked = vanilla_cache(decoder, tokens), vanilla_cache(decoder, tokens)
    expected_blend = sr.recompute_cacheblend(decoder, blended, tokens, ratio=0.4)

    for name, rows in (("ROW_CHUNK", 5), ("ATTENTION_ROW_CHUNK", 3), ("QUESTION_ROW_CHUNK", 1)):
        monkeypatch.setattr(sr, name, rows)

    assert sr.recompute_infoflow(decoder, chunked, tokens, question, **settings) == expected
    assert_same_cache(chunked, whole.layers)
    assert sr.recompute_cacheblend(decoder, blended_chunked, tokens, ratio=0.4) == expected_blend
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
        ({"token_ids": torch.zeros(3, dtype=torch.long)}, "cached tokens"),
        ({"question_ids": torch.zeros(0, dtype=torch.long)}, "question token"),
        ({"first_segment_tokens": 0}, "first_segment_tokens"),
        ({"scoring_layers": (3, 2)}, "scoring layers"),
        ({"scoring_layers": (LAYERS,)}, "scoring layers"),
    ),
)
def test_infoflow_rejects_malformed_requests_before_writing(decoder, tokens, question, change, message):
    cache = vanilla_cache(decoder, tokens)
    arguments = {"token_ids": tokens, "question_ids": question, "first_segment_tokens": SEGMENTS[0], "ratio": 0.15, "scoring_layers": SCORING, **change}
    with pytest.raises(ValueError, match=message):
        sr.recompute_infoflow(decoder, cache, arguments.pop("token_ids"), arguments.pop("question_ids"), **arguments)
    assert cache.written == []


def test_vllm_ops_refuse_models_they_do_not_support():
    class LlamaForCausalLM:
        pass

    with pytest.raises(ValueError, match="Qwen3ForCausalLM"):
        sr.VLLMQwen3Ops(LlamaForCausalLM())
