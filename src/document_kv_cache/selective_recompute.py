"""InfoFlow KV and CacheBlend: Vanilla KV artifacts plus per-request selective recomputation.

Both methods store exactly Vanilla KV's bytes: each document's pre-RoPE KV, computed
alone. They differ from it at serving time. After the engine adapter injects a
request's KV, a *selector* picks a fixed share of the cached tokens and a *recomputer*
runs only those through the model with full context, overwriting their KV in place.

This module is the engine-independent contract: each method's fixed configuration, its
authenticated operation descriptors, the handlers that implement them, and the
generators that stamp Vanilla's bytes with the method's own artifact identity. The
algorithms live in :mod:`vllm_kv_injection.selective_recompute`, which handlers import
only when they run, so importing this module needs no torch.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from importlib import import_module
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.reuse_contract import (
    EngineOperationRequest,
    PositionHandling,
    ReusePlan,
    RuntimeOperationDescriptor,
    RuntimeOperationHandlerRegistry,
    RuntimeOperationPhase,
    RuntimeOperationStage,
    runtime_operation_config_digest,
)

if TYPE_CHECKING:
    from document_kv_cache.kvpack import PackChunk
    from document_kv_cache.workflow import CacheBuildConfig, SourceChunk, SourceDocument, TrainingArtifacts

__all__ = [
    "CACHEBLEND_SELECTION",
    "CACHEBLEND_TOKEN_SELECTOR",
    "FULL_CONTEXT_RECOMPUTATION",
    "FULL_CONTEXT_RECOMPUTER",
    "INFOFLOW_KV_RATIOS",
    "INFOFLOW_KV_SELECTION",
    "INFOFLOW_KV_TOKEN_SELECTOR",
    "INFOFLOW_KV_TOKEN_SELECTORS",
    "SelectiveRecomputeChunkGenerator",
    "build_cacheblend_chunk_generator",
    "build_infoflow_kv_25_chunk_generator",
    "build_infoflow_kv_35_chunk_generator",
    "build_infoflow_kv_50_chunk_generator",
    "build_infoflow_kv_chunk_generator",
    "builtin_operation_handlers",
    "infoflow_kv_method",
    "infoflow_kv_selection",
    "selection_needs_question",
    "selective_recompute_method_config",
]

# Fixed before any Cachet measurement: both papers' 15% budget, InfoFlow KV's published
# scoring layers, and LMCache's CacheBlend check layer.
INFOFLOW_KV_SELECTION: Mapping[str, Any] = MappingProxyType(
    {
        "ratio": 0.15,
        "score": "question_attention_head_mean_l2",
        "scoring_layers": (22, 23, 24, 25),
        "eligible": "after_first_segment",
    }
)
# InfoFlow KV with a larger share of the cached tokens recomputed. Each is a method of its own,
# so its artifacts, requests, and results are never taken for the published 15%.
INFOFLOW_KV_RATIOS: Mapping[CacheGenerationMethod, float] = MappingProxyType(
    {
        CacheGenerationMethod.INFOFLOW_KV: 0.15,
        CacheGenerationMethod.INFOFLOW_KV_25: 0.25,
        CacheGenerationMethod.INFOFLOW_KV_35: 0.35,
        CacheGenerationMethod.INFOFLOW_KV_50: 0.5,
    }
)
CACHEBLEND_SELECTION: Mapping[str, Any] = MappingProxyType(
    {
        "ratio": 0.15,
        "score": "squared_key_change",
        "check_layer": 1,
        "eligible": "all_cached_tokens",
    }
)
FULL_CONTEXT_RECOMPUTATION: Mapping[str, Any] = MappingProxyType(
    {"fusion": "overwrite", "attention": "causal_over_updated_context"}
)


def _descriptor(strategy_id: str, config: Mapping[str, Any]) -> RuntimeOperationDescriptor:
    return RuntimeOperationDescriptor(
        strategy_id=strategy_id,
        version="1",
        config_digest=runtime_operation_config_digest(_plain(config)),
    )


def _plain(config: Mapping[str, Any]) -> dict[str, Any]:
    return {key: list(value) if isinstance(value, tuple) else value for key, value in config.items()}


def infoflow_kv_selection(method: CacheGenerationMethod | str) -> dict[str, Any]:
    """One InfoFlow KV method's selection: the published configuration at the method's own ratio."""

    return {**INFOFLOW_KV_SELECTION, "ratio": INFOFLOW_KV_RATIOS[CacheGenerationMethod(method)]}


INFOFLOW_KV_TOKEN_SELECTOR = _descriptor("cachet.infoflow_kv.question_attention", INFOFLOW_KV_SELECTION)
INFOFLOW_KV_TOKEN_SELECTORS: Mapping[CacheGenerationMethod, RuntimeOperationDescriptor] = MappingProxyType(
    {
        method: INFOFLOW_KV_TOKEN_SELECTOR
        if method == CacheGenerationMethod.INFOFLOW_KV
        else _descriptor(f"cachet.{method.value}.question_attention", infoflow_kv_selection(method))
        for method in INFOFLOW_KV_RATIOS
    }
)
CACHEBLEND_TOKEN_SELECTOR = _descriptor("cachet.cacheblend.key_change", CACHEBLEND_SELECTION)
FULL_CONTEXT_RECOMPUTER = _descriptor("cachet.full_context_recompute", FULL_CONTEXT_RECOMPUTATION)
_SELECTIONS: Mapping[CacheGenerationMethod, Mapping[str, Any]] = {
    **{method: infoflow_kv_selection(method) for method in INFOFLOW_KV_RATIOS},
    CacheGenerationMethod.CACHEBLEND: CACHEBLEND_SELECTION,
}


def selective_recompute_method_config(method: CacheGenerationMethod | str) -> dict[str, Any]:
    """Method configuration whose digest separates these artifacts from Vanilla KV's and each other's."""

    resolved = CacheGenerationMethod(method)
    if resolved not in _SELECTIONS:
        raise ValueError(f"{resolved.value} does not recompute tokens selectively")
    return {
        "method": resolved.value,
        "selection": _plain(_SELECTIONS[resolved]),
        "recomputation": _plain(FULL_CONTEXT_RECOMPUTATION),
    }


def selection_needs_question(reuse_plan: ReusePlan) -> bool:
    """Whether the plan's selector reads the question, which the request must then name."""

    return reuse_plan.token_selector in INFOFLOW_KV_TOKEN_SELECTORS.values()


def infoflow_kv_method(selector: RuntimeOperationDescriptor) -> CacheGenerationMethod:
    """The InfoFlow KV method whose token selector this is."""

    for method, descriptor in INFOFLOW_KV_TOKEN_SELECTORS.items():
        if descriptor == selector:
            return method
    raise ValueError(f"{selector.strategy_id!r} is not one of InfoFlow KV's token selectors")


@dataclass(frozen=True, slots=True)
class _AdapterHandler:
    """Calls a function of the vLLM adapter's algorithm module, imported on first use."""

    function: str

    def __call__(self, request: EngineOperationRequest) -> Any:
        return getattr(import_module("vllm_kv_injection.selective_recompute"), self.function)(request)


def builtin_operation_handlers() -> RuntimeOperationHandlerRegistry:
    """Cachet's own runtime-operation handlers, which backends use unless given a registry."""

    registry = RuntimeOperationHandlerRegistry()
    for phase, descriptor, function in (
        *((RuntimeOperationPhase.TOKEN_SELECT, selector, "handle_infoflow_selection") for selector in INFOFLOW_KV_TOKEN_SELECTORS.values()),
        (RuntimeOperationPhase.TOKEN_SELECT, CACHEBLEND_TOKEN_SELECTOR, "handle_cacheblend_selection"),
        (RuntimeOperationPhase.TOKEN_RECOMPUTE, FULL_CONTEXT_RECOMPUTER, "handle_recomputation"),
    ):
        registry = registry.with_handler(phase, descriptor, _AdapterHandler(function), stage=RuntimeOperationStage.ENGINE)
    return registry


class SelectiveRecomputeChunkGenerator:
    """Vanilla KV's pre-RoPE generator, with the artifacts named for a selective-recompute method."""

    pre_rope = True
    position_handling = PositionHandling.REROPE_AT_INJECTION

    def __init__(self, base: Any, method: CacheGenerationMethod | str) -> None:
        from document_kv_cache.transformers_generator import TransformersKVChunkGenerator

        if not isinstance(base, TransformersKVChunkGenerator):
            raise TypeError("base must be a TransformersKVChunkGenerator")
        if not base.pre_rope:
            raise ValueError("selective recomputation requires a pre-RoPE Transformers generator")
        self._base = base
        self.method = CacheGenerationMethod(method)
        self.method_config = selective_recompute_method_config(self.method)

    def __getattr__(self, name: str) -> Any:
        # Identity and tokenizer attributes (model_id, tokenizer, rope_theta,
        # layout, ...) are the base generator's.
        if name.startswith("__") or name == "_base":
            raise AttributeError(name)
        return getattr(self._base, name)

    def bind_layout(self, layout: Any) -> None:
        self._base.bind_layout(layout)

    def generate(
        self,
        *,
        document: SourceDocument,
        chunk: SourceChunk,
        config: CacheBuildConfig,
        training_artifacts: TrainingArtifacts | None = None,
    ) -> PackChunk:
        if config.cache_method != self.method:
            raise ValueError(f"this generator builds {self.method.value} artifacts only")
        return self._base.generate(document=document, chunk=chunk, config=config, training_artifacts=training_artifacts)


def build_infoflow_kv_chunk_generator() -> SelectiveRecomputeChunkGenerator:
    """Build the InfoFlow KV generator from the ``CACHET_TRANSFORMERS_*`` variables, as for Vanilla KV."""

    return _build(CacheGenerationMethod.INFOFLOW_KV)


def build_infoflow_kv_25_chunk_generator() -> SelectiveRecomputeChunkGenerator:
    """InfoFlow KV's generator for artifacts whose requests recompute 25% of the cached tokens."""

    return _build(CacheGenerationMethod.INFOFLOW_KV_25)


def build_infoflow_kv_35_chunk_generator() -> SelectiveRecomputeChunkGenerator:
    """InfoFlow KV's generator for artifacts whose requests recompute 35% of the cached tokens."""

    return _build(CacheGenerationMethod.INFOFLOW_KV_35)


def build_infoflow_kv_50_chunk_generator() -> SelectiveRecomputeChunkGenerator:
    """InfoFlow KV's generator for artifacts whose requests recompute 50% of the cached tokens."""

    return _build(CacheGenerationMethod.INFOFLOW_KV_50)


def build_cacheblend_chunk_generator() -> SelectiveRecomputeChunkGenerator:
    """Build the CacheBlend generator from the ``CACHET_TRANSFORMERS_*`` variables, as for Vanilla KV."""

    return _build(CacheGenerationMethod.CACHEBLEND)


def _build(method: CacheGenerationMethod) -> SelectiveRecomputeChunkGenerator:
    from document_kv_cache.transformers_generator import _build_transformers_kv_chunk_generator

    return SelectiveRecomputeChunkGenerator(_build_transformers_kv_chunk_generator(pre_rope=True), method)
