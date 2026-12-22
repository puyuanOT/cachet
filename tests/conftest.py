"""Fixtures shared by tests of more than one module."""

from __future__ import annotations

from dataclasses import replace

import pytest

from document_kv_cache import methods


@pytest.fixture
def planned_method(monkeypatch: pytest.MonkeyPatch) -> str:
    """Id of a registered method that is not implemented, which no built-in method is."""

    planned = replace(
        methods.method_spec("cacheblend"),
        method="planned_method",
        implemented=False,
        lifecycle=methods.MethodLifecycle(
            code_status=methods.MethodCodeStatus.PLANNED,
            upstream_reproduction=methods.UpstreamReproductionStatus.NOT_REPRODUCED,
        ),
    )
    monkeypatch.setattr(methods, "DEFAULT_METHOD_REGISTRY", methods.DEFAULT_METHOD_REGISTRY.with_spec(planned))
    return planned.method_id
