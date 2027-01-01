"""Selective recomputation of cached document KV: InfoFlow KV and CacheBlend.

Both methods reuse Vanilla KV's independently computed documents and, per request,
recompute a small fixed share of the cached tokens with full context, overwriting
their keys and values in place. They differ in how they choose the tokens:

- InfoFlow KV (arXiv 2603.05353) runs the question over the cached context and takes
  the tokens it attends to most at a few middle layers. The first segment is never
  chosen: nothing precedes it, so its KV is already exact.
- CacheBlend (arXiv 2405.16444), with LMCache's rule, runs every cached token through
  layer 0 with full context and takes the tokens whose layer-1 keys then differ most
  from the cached ones.

The functions here are the algorithm alone. They see the model through
:class:`DecoderOps` and the request's cached KV through :class:`CachedKV`, so CPU
tests can run them on a tiny decoder. :class:`VLLMQwen3Ops` and
:class:`TritonCachedKV` adapt vLLM 0.30.0's Qwen3 modules and packed KV pages.
Nothing here schedules requests, decodes tokens, or allocates blocks.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from document_kv_cache.reuse_contract import EngineOperationRequest
from document_kv_cache.rope import apply_rope_to_keys, rope_cos_sin
from document_kv_cache.selective_recompute import (
    CACHEBLEND_SELECTION,
    INFOFLOW_KV_RATIOS,
    INFOFLOW_KV_SELECTION,
    infoflow_kv_method,
)

__all__ = [
    "CachedKV",
    "DecoderOps",
    "RecomputeContext",
    "TokenSelection",
    "TritonCachedKV",
    "VLLMQwen3Ops",
    "cached_attention",
    "handle_cacheblend_selection",
    "handle_infoflow_selection",
    "handle_recomputation",
    "infoflow_scores",
    "recompute_selection",
    "select_cacheblend",
    "select_highest",
    "select_infoflow",
    "selection_count",
]

# Rows per step for work whose buffers grow with the number of tokens processed:
# an MLP over 32K tokens would otherwise need more than 1 GiB at once.
ROW_CHUNK = 4096
ATTENTION_ROW_CHUNK = 1024
QUESTION_ROW_CHUNK = 64


class DecoderOps(Protocol):
    """One decoder's layer operations, split where recomputation replaces keys and values."""

    num_layers: int
    rope_theta: float
    rotary_dim: int

    def embed(self, token_ids: Any) -> Any:
        """Token embeddings, ``[tokens, hidden]``."""

    def project(self, layer: int, hidden: Any) -> tuple[Any, Any, Any]:
        """The layer's normalized queries, keys, and values before RoPE, each ``[tokens, heads, head_dim]``."""

    def finish(self, layer: int, hidden: Any, attention: Any) -> Any:
        """The layer's output from its input and its attention output ``[tokens, query_heads * head_dim]``."""


class CachedKV(Protocol):
    """One request's cached context KV, with keys rotated to their absolute positions from 0."""

    token_count: int

    def read(self, layer: int) -> tuple[Any, Any]:
        """The layer's keys and values, each ``[tokens, kv_heads, head_dim]``."""

    def write(self, layer: int, positions: Any, keys: Any, values: Any) -> None:
        """Overwrite the keys and values at ``positions``."""


@dataclass(frozen=True, slots=True)
class RecomputeContext:
    """What a selector and the recomputer see of one request.

    ``token_ids`` are the cached context's tokens and ``question_ids`` the question's
    own, or None if the request did not name them. ``first_segment_tokens`` counts the
    cached tokens of the first segment, which nothing precedes.
    """

    ops: DecoderOps
    cache: CachedKV
    token_ids: Any
    question_ids: Any | None
    first_segment_tokens: int


@dataclass(frozen=True, slots=True)
class TokenSelection:
    """The cached tokens to recompute, and where their recomputation starts.

    ``positions`` is ascending, and ``hidden`` holds those tokens' input to
    ``first_layer``.
    """

    positions: Any
    hidden: Any
    first_layer: int
    context_tokens: int
    eligible_tokens: int


def selection_count(context_tokens: int, ratio: float, *, eligible_tokens: int) -> int:
    """Tokens to recompute: ``ratio`` of the whole context, rounded down, at least 1, within the eligible ones."""

    if not 0 < ratio <= 1:
        raise ValueError("recompute ratio must be in (0, 1]")
    if eligible_tokens <= 0:
        return 0
    return min(max(1, int(context_tokens * ratio)), eligible_tokens)


def select_highest(scores: Any, count: int, *, first_eligible: int = 0) -> Any:
    """Positions of the ``count`` highest scores from ``first_eligible`` on, ascending; ties go to the earlier token."""

    torch = _torch()
    eligible = scores[first_eligible:]
    if not bool(torch.isfinite(eligible).all()):
        raise ValueError("recompute scores must be finite")
    order = torch.sort(eligible, descending=True, stable=True).indices[:count]
    return torch.sort(order).values + first_eligible


def cached_attention(query: Any, key: Any, value: Any, query_positions: Any) -> Any:
    """Causal attention of a sorted subset of positions over keys at positions ``0..len(key)-1``.

    ``query`` is ``[rows, query_heads, head_dim]``, and ``key`` and ``value`` are
    ``[tokens, kv_heads, head_dim]``. Returns ``[rows, query_heads * head_dim]``.
    Rows are processed in chunks, each against only the keys it can see.
    """

    torch = _torch()
    attend = torch.nn.functional.scaled_dot_product_attention
    rows, tokens = int(query.shape[0]), int(key.shape[0])
    groups = int(query.shape[1]) // int(key.shape[1])
    keys = key.transpose(0, 1).repeat_interleave(groups, dim=0)[None]
    values = value.transpose(0, 1).repeat_interleave(groups, dim=0)[None]
    queries = query.transpose(0, 1)[None]
    if rows == tokens:
        return attend(queries, keys, values, is_causal=True)[0].transpose(0, 1).flatten(1)
    key_positions = torch.arange(tokens, device=query.device)
    outputs = []
    for start in range(0, rows, ATTENTION_ROW_CHUNK):
        positions = query_positions[start : start + ATTENTION_ROW_CHUNK]
        visible = int(positions[-1]) + 1
        mask = positions[:, None] >= key_positions[None, :visible]
        chunk = attend(queries[:, :, start : start + ATTENTION_ROW_CHUNK], keys[:, :, :visible], values[:, :, :visible], attn_mask=mask)
        outputs.append(chunk[0].transpose(0, 1).flatten(1))
    return torch.cat(outputs)


def infoflow_scores(ops: DecoderOps, cache: CachedKV, question_ids: Any, scoring_layers: Sequence[int]) -> Any:
    """How strongly the question attends to each cached token, ``[tokens]``.

    The question's tokens follow the context and run through the layers up to the last
    scoring layer. At each scoring layer the attention weights are averaged over heads
    and reduced over the question's tokens with an L2 norm; the score is the mean over
    scoring layers. As in the authors' code, each weight is normalized over every
    question token, including later ones; the hidden states themselves stay causal.
    """

    torch = _torch()
    layers = _validated_scoring_layers(scoring_layers, ops.num_layers)
    context, length = cache.token_count, int(question_ids.numel())
    positions = torch.arange(context, context + length, device=question_ids.device)
    hidden = ops.embed(question_ids)
    total = torch.zeros(context, dtype=torch.float32, device=question_ids.device)
    for layer in range(layers[-1] + 1):
        query, key, value = _rotated(ops, *ops.project(layer, hidden), positions)
        cached_key, cached_value = cache.read(layer)
        key = torch.cat((cached_key, key.to(cached_key.dtype)))
        if layer in layers:
            total += _question_attention_norm(query, key)[:context]
        if layer < layers[-1]:
            value = torch.cat((cached_value, value.to(cached_value.dtype)))
            hidden = _finish(ops, layer, hidden, cached_attention(query, key, value, positions))
    return total / len(layers)


def select_infoflow(context: RecomputeContext, *, ratio: float, scoring_layers: Sequence[int]) -> TokenSelection:
    """Select the cached tokens the question attends to most, to recompute through every layer.

    Nothing is selected from a context of one segment: its KV already equals full
    prefill's.
    """

    ops, token_ids = context.ops, context.token_ids
    tokens = _validated_context(context.cache, token_ids)
    first = context.first_segment_tokens
    if not 0 < first <= tokens:
        raise ValueError("first_segment_tokens must be within the cached context")
    if context.question_ids is None or int(context.question_ids.numel()) == 0:
        raise ValueError("InfoFlow KV needs at least one question token")
    count = selection_count(tokens, ratio, eligible_tokens=tokens - first)
    if count:
        scores = infoflow_scores(ops, context.cache, context.question_ids, scoring_layers)
        positions = select_highest(scores, count, first_eligible=first)
    else:
        positions = token_ids.new_empty(0)
    return TokenSelection(positions, ops.embed(token_ids[positions]), 0, tokens, tokens - first)


def select_cacheblend(context: RecomputeContext, *, ratio: float) -> TokenSelection:
    """Select the cached tokens whose layer-1 keys full context changes most.

    Layer 0 runs for every token with full context. Its keys and values depend only on
    each token itself, so the cached ones are already right. At layer 1 the tokens with
    the largest squared key change are selected, and recomputation starts there.
    """

    torch = _torch()
    ops, cache, token_ids = context.ops, context.cache, context.token_ids
    tokens = _validated_context(cache, token_ids)
    if ops.num_layers < 2:
        raise ValueError("CacheBlend selects tokens at layer 1")
    every = torch.arange(tokens, device=token_ids.device)
    hidden = ops.embed(token_ids)
    query, key, value = _rotated(ops, *_project(ops, 0, hidden), every)
    hidden = _finish(ops, 0, hidden, cached_attention(query, key, value, every))
    del query, key, value
    _, key, _ = _rotated(ops, *_project(ops, 1, hidden), every)
    cached_key, _ = cache.read(1)
    change = (key.float() - cached_key.float()).square().sum(dim=(1, 2))
    positions = select_highest(change, selection_count(tokens, ratio, eligible_tokens=tokens))
    return TokenSelection(positions, hidden[positions], 1, tokens, tokens)


def recompute_selection(ops: DecoderOps, cache: CachedKV, selection: TokenSelection) -> None:
    """Run the selected tokens to the last layer, overwriting their KV in ``cache``.

    At each layer their new keys and values are written first, and they then attend to
    the updated context up to themselves, so a recomputed token sees other recomputed
    tokens' new KV.
    """

    positions, hidden = selection.positions, selection.hidden
    if int(positions.numel()) == 0:
        return
    for layer in range(selection.first_layer, ops.num_layers):
        query, key, value = _rotated(ops, *_project(ops, layer, hidden), positions)
        cache.write(layer, positions, key, value)
        if layer + 1 < ops.num_layers:
            hidden = _finish(ops, layer, hidden, cached_attention(query, *cache.read(layer), positions))


def handle_infoflow_selection(request: EngineOperationRequest) -> TokenSelection:
    """Engine-stage handler for InfoFlow KV's token selectors; the selector names the ratio."""

    ratio = INFOFLOW_KV_RATIOS[infoflow_kv_method(request.descriptor)]
    return select_infoflow(_context(request), ratio=ratio, scoring_layers=INFOFLOW_KV_SELECTION["scoring_layers"])


def handle_cacheblend_selection(request: EngineOperationRequest) -> TokenSelection:
    """Engine-stage handler for CacheBlend's token selector."""

    return select_cacheblend(_context(request), ratio=CACHEBLEND_SELECTION["ratio"])


def handle_recomputation(request: EngineOperationRequest) -> None:
    """Engine-stage handler for both methods' recomputer."""

    context = _context(request)
    if not isinstance(request.selection, TokenSelection):
        raise TypeError("recomputation needs a TokenSelection")
    recompute_selection(context.ops, context.cache, request.selection)


class TritonCachedKV:
    """A request's cached context inside vLLM 0.30.0's packed KV pages.

    Each page is ``[block, kv_heads, block_size, 2 * head_dim]`` with keys then values
    in the last dimension. ``slots`` maps context position to ``block * block_size +
    offset``, as :func:`vllm_kv_injection.paged_kv_copy.slot_mapping_from_blocks` returns.
    """

    def __init__(self, pages: Sequence[Any], slots: Any, *, block_size: int) -> None:
        self._pages = tuple(pages)
        self._blocks, self._offsets = slots // block_size, slots % block_size
        self.token_count = int(slots.numel())

    def read(self, layer: int) -> tuple[Any, Any]:
        packed = self._pages[layer][self._blocks, :, self._offsets]
        head_dim = packed.shape[-1] // 2
        return packed[..., :head_dim], packed[..., head_dim:]

    def write(self, layer: int, positions: Any, keys: Any, values: Any) -> None:
        page = self._pages[layer]
        packed = _torch().cat((keys, values), dim=-1).to(page.dtype)
        page[self._blocks[positions], :, self._offsets[positions]] = packed


class VLLMQwen3Ops:
    """:class:`DecoderOps` over the Qwen3 model a vLLM 0.30.0 worker has loaded."""

    def __init__(self, model: Any) -> None:
        if type(model).__name__ != "Qwen3ForCausalLM":
            raise ValueError(f"selective recompute supports Qwen3ForCausalLM, not {type(model).__name__}")
        self._embed, self._layers = model.model.embed_tokens, tuple(model.model.layers)
        attention = self._layers[0].self_attn
        if attention.num_heads != attention.total_num_heads or len(self._layers) != model.config.num_hidden_layers:
            raise ValueError("selective recompute supports one GPU per model: no tensor or pipeline parallelism")
        rope = dict(model.config.rope_parameters)
        if rope.get("rope_type", "default") != "default":
            raise ValueError(f"selective recompute supports default RoPE, not {rope['rope_type']!r}")
        self.num_layers = len(self._layers)
        self.rope_theta = float(rope["rope_theta"])
        self.rotary_dim = int(attention.head_dim)

    def embed(self, token_ids: Any) -> Any:
        return self._embed(token_ids)

    def project(self, layer: int, hidden: Any) -> tuple[Any, Any, Any]:
        block = self._layers[layer]
        attention = block.self_attn
        projected, _ = attention.qkv_proj(block.input_layernorm(hidden))
        query, key, value = (
            part.unflatten(-1, (-1, attention.head_dim))
            for part in projected.split((attention.q_size, attention.kv_size, attention.kv_size), dim=-1)
        )
        return attention.q_norm(query), attention.k_norm(key), value

    def finish(self, layer: int, hidden: Any, attention: Any) -> Any:
        block = self._layers[layer]
        output, _ = block.self_attn.o_proj(attention)
        hidden = hidden + output
        return hidden + block.mlp(block.post_attention_layernorm(hidden))


def _context(request: EngineOperationRequest) -> RecomputeContext:
    if not isinstance(request.engine_context, RecomputeContext):
        raise TypeError("selective recomputation needs a RecomputeContext")
    return request.engine_context


def _rotated(ops: DecoderOps, query: Any, key: Any, value: Any, positions: Any) -> tuple[Any, Any, Any]:
    cos, sin = rope_cos_sin(positions, head_dim=int(key.shape[-1]), rope_theta=ops.rope_theta, device=key.device, rotary_dim=ops.rotary_dim)
    rotate = {"rotary_dim": ops.rotary_dim, "cos": cos, "sin": sin}
    return apply_rope_to_keys(query, **rotate), apply_rope_to_keys(key, **rotate), value


def _project(ops: DecoderOps, layer: int, hidden: Any) -> tuple[Any, Any, Any]:
    if hidden.shape[0] <= ROW_CHUNK:
        return ops.project(layer, hidden)
    parts = [ops.project(layer, rows) for rows in hidden.split(ROW_CHUNK)]
    query, key, value = (_torch().cat(column) for column in zip(*parts, strict=True))
    return query, key, value


def _finish(ops: DecoderOps, layer: int, hidden: Any, attention: Any) -> Any:
    if hidden.shape[0] <= ROW_CHUNK:
        return ops.finish(layer, hidden, attention)
    pairs = zip(hidden.split(ROW_CHUNK), attention.split(ROW_CHUNK), strict=True)
    return _torch().cat([ops.finish(layer, rows, attended) for rows, attended in pairs])


def _question_attention_norm(query: Any, key: Any) -> Any:
    torch = _torch()
    groups = int(query.shape[1]) // int(key.shape[1])
    keys = key.transpose(0, 1).repeat_interleave(groups, dim=0).transpose(1, 2)
    squared = torch.zeros(key.shape[0], dtype=torch.float32, device=key.device)
    for rows in query.split(QUESTION_ROW_CHUNK):
        logits = torch.matmul(rows.transpose(0, 1), keys) * query.shape[-1] ** -0.5
        squared += torch.softmax(logits, dim=-1, dtype=torch.float32).mean(dim=0).square().sum(dim=0)
    return squared.sqrt()


def _validated_context(cache: CachedKV, token_ids: Any) -> int:
    context = int(cache.token_count)
    if context <= 0 or token_ids.dim() != 1 or int(token_ids.numel()) != context:
        raise ValueError(f"token_ids must hold the {context} cached tokens")
    return context


def _validated_scoring_layers(layers: Sequence[int], num_layers: int) -> tuple[int, ...]:
    ordered = tuple(layers)
    if not ordered or list(ordered) != sorted(set(ordered)) or ordered[0] < 0 or ordered[-1] >= num_layers:
        raise ValueError(f"scoring layers must be increasing layer indices below {num_layers}")
    return ordered


def _torch() -> Any:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - optional runtime dependency.
        raise RuntimeError("selective recompute requires torch at runtime") from exc
    return torch
