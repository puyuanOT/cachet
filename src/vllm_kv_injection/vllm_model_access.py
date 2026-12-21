"""Lets Cachet's vLLM provider reach the model its worker has loaded.

vLLM 0.30.0 gives a KV connector its KV cache pages but not the model. Methods that
recompute cached tokens need the model's layers, so this module registers as a vLLM
general plugin (entry point group ``vllm.general_plugins``), which vLLM runs in every
process before loading a model. The plugin wraps the base model loader to remember,
by weak reference, each model it returns. It changes nothing about how the model is
built, loaded, or run.
"""

from __future__ import annotations

import functools
import weakref
from typing import Any

__all__ = ["loaded_vllm_model", "register"]

_loaded_models: list[weakref.ref[Any]] = []


def register() -> None:
    """vLLM general plugin entry point; safe to call more than once."""

    from vllm.model_executor.model_loader.base_loader import BaseModelLoader

    original = BaseModelLoader.load_model
    if getattr(original, "_cachet_remembers_model", False):
        return

    @functools.wraps(original)
    def load_model(self: Any, *args: Any, **kwargs: Any) -> Any:
        model = original(self, *args, **kwargs)
        _loaded_models.append(weakref.ref(model))
        return model

    load_model._cachet_remembers_model = True  # type: ignore[attr-defined]
    BaseModelLoader.load_model = load_model


def loaded_vllm_model() -> Any:
    """The one model this worker process has loaded."""

    models = [model for model in (reference() for reference in _loaded_models) if model is not None]
    if len(models) != 1:
        raise RuntimeError(
            f"selective recomputation needs exactly one loaded vLLM model, found {len(models)}. Cachet's vLLM "
            "plugin records it: install cachet-kv in the vLLM environment, leave VLLM_PLUGINS unset or include "
            "'cachet', and do not use a draft model"
        )
    return models[0]
