"""Tests for the method <-> pre-computation correspondence registry."""

from dataclasses import replace

import pytest

from document_kv_cache.artifact_identity import (
    ADAPTER_KIND_PROMPT_SLOTS,
    ADAPTER_KIND_READER_LORA,
    AdapterIdentity,
    ArtifactIdentity,
)
from document_kv_cache.methods import (
    BASELINE_PREFILL_ARM,
    CACHET_CONNECTOR_MODE,
    DOCUMENT_KV_CACHE_ARM,
    ENGINE_NATIVE_EXECUTION,
    FULL_PREFIX_HANDOFF_TOPOLOGY,
    HandoffTopologySpec,
    METHOD_SPECS,
    MethodCodeStatus,
    MethodLifecycle,
    MethodRegistry,
    MethodSpec,
    MethodValidationStatus,
    NON_BENCHMARK_METHODS,
    PER_DOCUMENT_HANDOFF_TOPOLOGY,
    PREAMBLE_AND_PER_DOCUMENT_HANDOFF_TOPOLOGY,
    UpstreamReproductionStatus,
    default_method_registry,
    method_spec,
    validate_registered_reuse_plan,
)
from document_kv_cache.models import CacheGenerationMethod
from document_kv_cache.selective_recompute import (
    CACHEBLEND_TOKEN_SELECTOR,
    FULL_CONTEXT_RECOMPUTER,
    INFOFLOW_KV_TOKEN_SELECTOR,
)
from document_kv_cache.reuse_contract import (
    ENGINE_NATIVE_ARTIFACT_FORMAT,
    PayloadDecodeStage,
    PositionHandling,
    PrefixCoverage,
    TokenRecomputePolicy,
)

ENGINE_NATIVE_METHOD = MethodSpec(
    method="example.engine_native",
    display_name="Engine-native example",
    arm_id=DOCUMENT_KV_CACHE_ARM,
    connector_mode="example_engine_native",
    pre_rope=False,
    selective_recompute=False,
    implemented=True,
    artifact_version="external-v1",
    execution_kind=ENGINE_NATIVE_EXECUTION,
    artifact_format=ENGINE_NATIVE_ARTIFACT_FORMAT,
    payload_decode_stage=PayloadDecodeStage.ENGINE_NATIVE,
    description="Application-provided engine-native connector method.",
)


def test_every_cache_generation_method_has_a_spec_or_is_excluded():
    # Guard: any new CacheGenerationMethod must either declare a pre-computation
    # contract or be explicitly marked a non-benchmark label.
    for method in CacheGenerationMethod:
        assert method in METHOD_SPECS or method in NON_BENCHMARK_METHODS, method


def test_registry_keys_match_their_specs():
    for method, spec in METHOD_SPECS.items():
        assert isinstance(spec, MethodSpec)
        assert spec.method is method
        assert spec.display_name and spec.description


def test_method_spec_accepts_enum_and_string():
    assert method_spec(CacheGenerationMethod.CACHEBLEND).method is CacheGenerationMethod.CACHEBLEND
    assert method_spec("cacheblend").method is CacheGenerationMethod.CACHEBLEND


def test_method_spec_rejects_non_benchmark_methods():
    for method in NON_BENCHMARK_METHODS:
        with pytest.raises(KeyError):
            method_spec(method)


def test_implemented_specs_reference_valid_arms_and_connectors():
    from document_kv_cache.benchmarks import BASELINE_PREFILL_ARM as arm_baseline
    from document_kv_cache.benchmarks import CACHE_REUSE_ARM as arm_cache

    # The literals in methods.py must stay in sync with their canonical definitions.
    assert BASELINE_PREFILL_ARM == arm_baseline
    assert DOCUMENT_KV_CACHE_ARM == arm_cache
    valid_arms = {arm_baseline, arm_cache}
    for spec in METHOD_SPECS.values():
        assert spec.arm_id in valid_arms, spec
        assert spec.connector_mode == CACHET_CONNECTOR_MODE, spec


def test_builtin_executable_methods_are_registered_as_implemented():
    implemented = {method for method, spec in METHOD_SPECS.items() if spec.implemented}
    assert implemented == {
        CacheGenerationMethod.FULL_PREFIX_PREFILL,
        CacheGenerationMethod.VANILLA_PREFILL,
        CacheGenerationMethod.KV_PACKET,
        CacheGenerationMethod.ATTUNER,
        CacheGenerationMethod.CACHEBLEND,
        CacheGenerationMethod.INFOFLOW_KV,
        CacheGenerationMethod.INFOFLOW_KV_25,
        CacheGenerationMethod.INFOFLOW_KV_35,
        CacheGenerationMethod.INFOFLOW_KV_50,
    }


def test_vanilla_kv_is_pre_rope_without_recompute():
    spec = method_spec(CacheGenerationMethod.VANILLA_PREFILL)
    assert spec.pre_rope is True
    assert spec.selective_recompute is False
    assert spec.artifact_version == "2"


def test_full_prefix_control_has_a_distinct_method_identity():
    spec = method_spec(CacheGenerationMethod.FULL_PREFIX_PREFILL)
    assert spec.method_id == "full_prefix_prefill"
    assert spec.pre_rope is False
    assert spec.implemented is True


def test_builtin_handoff_topology_is_method_owned_and_immutable():
    full_prefix = method_spec(CacheGenerationMethod.FULL_PREFIX_PREFILL)
    vanilla = method_spec(CacheGenerationMethod.VANILLA_PREFILL)

    assert full_prefix.handoff_topology == FULL_PREFIX_HANDOFF_TOPOLOGY
    assert vanilla.handoff_topology == PER_DOCUMENT_HANDOFF_TOPOLOGY
    with pytest.raises((AttributeError, TypeError)):
        vanilla.handoff_topology.segment_per_document = False  # type: ignore[misc,union-attr]


def test_custom_handoff_topology_can_leave_segmentation_method_defined():
    topology = HandoffTopologySpec(
        topology_id="custom.paired_windows",
        segment_per_document=None,
    )
    spec = MethodSpec(
        method="custom.paired_windows",
        display_name="Custom paired windows",
        arm_id=DOCUMENT_KV_CACHE_ARM,
        connector_mode=CACHET_CONNECTOR_MODE,
        pre_rope=False,
        selective_recompute=False,
        implemented=False,
        handoff_topology=topology,
        description="Custom method owns a non-document physical topology.",
    )

    spec.validate_handoff_generation_mode(segment_per_document=False)
    spec.validate_handoff_generation_mode(segment_per_document=True)


@pytest.mark.parametrize(
    ("method", "selector"),
    (
        (CacheGenerationMethod.CACHEBLEND, CACHEBLEND_TOKEN_SELECTOR),
        (CacheGenerationMethod.INFOFLOW_KV, INFOFLOW_KV_TOKEN_SELECTOR),
    ),
)
def test_selective_methods_recompute_pre_rope_document_kv(method, selector):
    spec = method_spec(method)
    plan = spec.reuse_plan()

    assert spec.pre_rope is True and spec.selective_recompute is True
    assert plan.requires_selective_recompute
    assert (plan.token_selector, plan.token_recomputer) == (selector, FULL_CONTEXT_RECOMPUTER)
    assert spec.handoff_topology == PER_DOCUMENT_HANDOFF_TOPOLOGY
    assert spec.generator_factory == f"document_kv_cache.selective_recompute:build_{spec.method_id}_chunk_generator"


def test_kv_packet_is_runnable_with_complete_prefix_coverage_and_an_adapter():
    spec = method_spec(CacheGenerationMethod.KV_PACKET)
    assert spec.implemented is True
    assert spec.pre_rope is True
    assert spec.generator_factory == "document_kv_cache.kv_packet:build_kv_packet_chunk_generator"
    assert spec.handoff_topology == PREAMBLE_AND_PER_DOCUMENT_HANDOFF_TOPOLOGY
    assert spec.requires_adapter_identity is True
    assert spec.lifecycle == MethodLifecycle(
        code_status=MethodCodeStatus.RUNNABLE,
        upstream_reproduction=UpstreamReproductionStatus.REPRODUCED,
        engine_validation=MethodValidationStatus.PASSED,
        live_canary=MethodValidationStatus.PASSED,
        publication_evidence=MethodValidationStatus.PASSED,
    )
    plan = spec.reuse_plan()
    assert plan.prefix_coverage == PrefixCoverage.COMPLETE
    assert plan.position_handling == PositionHandling.REROPE_AT_INJECTION
    assert plan.token_recompute_policy == TokenRecomputePolicy.NONE
    assert spec.load_generator_factory().__name__ == "build_kv_packet_chunk_generator"


def test_attuner_reads_vanilla_payloads_completely_through_a_reader_adapter():
    spec = method_spec(CacheGenerationMethod.ATTUNER)
    vanilla = method_spec(CacheGenerationMethod.VANILLA_PREFILL)
    assert spec.implemented is True
    assert spec.generator_factory == "document_kv_cache.attuner:build_attuner_chunk_generator"
    assert spec.handoff_topology == vanilla.handoff_topology == PER_DOCUMENT_HANDOFF_TOPOLOGY
    assert (spec.pre_rope, spec.position_handling) == (vanilla.pre_rope, vanilla.position_handling)
    assert spec.requires_adapter_identity is True
    assert spec.adapter_kind == ADAPTER_KIND_READER_LORA
    assert method_spec(CacheGenerationMethod.KV_PACKET).adapter_kind == ADAPTER_KIND_PROMPT_SLOTS
    assert spec.lifecycle == MethodLifecycle(
        code_status=MethodCodeStatus.RUNNABLE,
        upstream_reproduction=UpstreamReproductionStatus.REPRODUCED,
        engine_validation=MethodValidationStatus.PASSED,
        live_canary=MethodValidationStatus.PASSED,
        publication_evidence=MethodValidationStatus.PASSED,
    )
    plan = spec.reuse_plan()
    assert plan.prefix_coverage == PrefixCoverage.COMPLETE
    assert plan.token_recompute_policy == TokenRecomputePolicy.NONE
    assert (plan.payload_decoder, plan.token_selector, plan.token_recomputer) == (None, None, None)
    assert spec.load_generator_factory().__name__ == "build_attuner_chunk_generator"


def test_method_adapter_kind_requires_an_adapter_and_a_known_kind():
    base = method_spec(CacheGenerationMethod.VANILLA_PREFILL)
    assert replace(base, method="example.adapted", requires_adapter_identity=True).adapter_kind == ADAPTER_KIND_PROMPT_SLOTS
    with pytest.raises(ValueError, match="adapter_kind requires"):
        replace(base, method="example.adapted", adapter_kind=ADAPTER_KIND_READER_LORA)
    with pytest.raises(ValueError, match="adapter_kind must be one of"):
        replace(base, method="example.adapted", requires_adapter_identity=True, adapter_kind="other")


def test_preamble_topology_counts_one_segment_more_than_documents():
    topology = PREAMBLE_AND_PER_DOCUMENT_HANDOFF_TOPOLOGY
    topology.validate_attested_counts(method_id="kv_packet", document_count=3, segment_count=4)
    with pytest.raises(ValueError, match="segment_count=4"):
        topology.validate_attested_counts(method_id="kv_packet", document_count=3, segment_count=3)
    with pytest.raises(ValueError, match="segment_per_document=True"):
        topology.validate_generation_mode(method_id="kv_packet", segment_per_document=False)
    with pytest.raises(ValueError, match="requires segment_per_document=True"):
        HandoffTopologySpec(topology_id="bad", segment_per_document=False, leading_segments=1)


def test_registered_plan_requires_the_method_adapter_identity():
    vanilla = method_spec(CacheGenerationMethod.VANILLA_PREFILL)
    kv_packet = method_spec(CacheGenerationMethod.KV_PACKET)
    identity = ArtifactIdentity(
        method_id="kv_packet",
        method_version=kv_packet.artifact_version,
        method_config_digest="0" * 64,
        model_id="model",
        model_revision="rev",
        tokenizer_id="model",
        tokenizer_revision="rev",
        lora_id="none",
        prompt_template_version="v1",
        layout_version="v1",
        kv_dtype="bfloat16",
        block_size=16,
        payload_axis_order="token_major",
        key_position_encoding="pre_rope",
        rope_theta=10_000.0,
        rope_rotary_dim=4,
    )
    adapter = AdapterIdentity(
        adapter_sha256="a" * 64,
        header_slots=8,
        trailer_slots=8,
        placeholder_token_id=7,
        source="test-adapter",
    )

    with pytest.raises(ValueError, match="adapter"):
        validate_registered_reuse_plan(kv_packet.reuse_plan(), artifact_identity=identity)
    validate_registered_reuse_plan(kv_packet.reuse_plan(), artifact_identity=replace(identity, adapter=adapter))
    vanilla_identity = replace(identity, method_id="vanilla_prefill", method_version=vanilla.artifact_version)
    with pytest.raises(ValueError, match="adapter"):
        validate_registered_reuse_plan(vanilla.reuse_plan(), artifact_identity=replace(vanilla_identity, adapter=adapter))
    with pytest.raises(ValueError, match="prefix_coverage"):
        validate_registered_reuse_plan(replace(kv_packet.reuse_plan(), prefix_coverage=PrefixCoverage.BLOCK_ALIGNED))

    attuner = method_spec(CacheGenerationMethod.ATTUNER)
    reader = AdapterIdentity(
        kind=ADAPTER_KIND_READER_LORA,
        adapter_sha256="b" * 64,
        source="test-reader",
        train_config_sha256="c" * 64,
        rank=8,
        alpha=16.0,
        target_modules=("q_proj",),
        layers=(0, 1),
        base_model_id="model",
        base_model_revision="rev",
        merged_checkpoint_sha256="d" * 64,
    )
    attuner_identity = replace(identity, method_id="attuner", method_version=attuner.artifact_version)
    validate_registered_reuse_plan(attuner.reuse_plan(), artifact_identity=replace(attuner_identity, adapter=reader))
    for wrong in (None, adapter):
        with pytest.raises(ValueError, match="adapter"):
            validate_registered_reuse_plan(attuner.reuse_plan(), artifact_identity=replace(attuner_identity, adapter=wrong))
    with pytest.raises(ValueError, match="adapter"):
        validate_registered_reuse_plan(kv_packet.reuse_plan(), artifact_identity=replace(identity, adapter=reader))


def test_application_engine_native_method_registers_without_generator():
    registry = default_method_registry().with_spec(ENGINE_NATIVE_METHOD)
    spec = registry.get("example.engine_native", require_implemented=True)
    assert spec is ENGINE_NATIVE_METHOD
    assert spec.execution_kind == ENGINE_NATIVE_EXECUTION
    assert spec.generator_factory is None


def test_default_registry_is_immutable_and_supports_custom_methods():
    registry = default_method_registry()
    assert isinstance(registry, MethodRegistry)
    with pytest.raises(TypeError):
        registry.specs["custom"] = method_spec(CacheGenerationMethod.VANILLA_PREFILL)  # type: ignore[index]

    custom = MethodSpec(
        method="opentable.experimental",
        display_name="OpenTable experimental",
        arm_id=DOCUMENT_KV_CACHE_ARM,
        connector_mode=CACHET_CONNECTOR_MODE,
        pre_rope=False,
        selective_recompute=False,
        implemented=False,
        description="Application-provided method scaffold.",
    )
    extended = registry.with_spec(custom)
    assert "opentable.experimental" not in registry
    assert extended.get("opentable.experimental") is custom


def test_unimplemented_method_fails_before_execution(planned_method):
    with pytest.raises(NotImplementedError, match=planned_method):
        default_method_registry().get(
            planned_method,
            require_implemented=True,
        )


def test_method_validates_generator_capabilities():
    class PreRopeGenerator:
        pre_rope = True

        def generate(self):
            raise AssertionError

    method_spec(CacheGenerationMethod.VANILLA_PREFILL).validate_generator(PreRopeGenerator())

    class PostRopeGenerator(PreRopeGenerator):
        pre_rope = False

    with pytest.raises(ValueError, match="requires pre_rope=True"):
        method_spec(CacheGenerationMethod.VANILLA_PREFILL).validate_generator(PostRopeGenerator())


def test_method_loads_declared_generator_factory() -> None:
    factory = method_spec(CacheGenerationMethod.VANILLA_PREFILL).load_generator_factory()

    assert callable(factory)
    assert factory.__name__ == "build_pre_rope_transformers_kv_chunk_generator"


def test_engine_native_method_has_no_generator_factory() -> None:
    with pytest.raises(ValueError, match="engine-native"):
        ENGINE_NATIVE_METHOD.load_generator_factory()


def test_method_spec_is_frozen():
    spec = method_spec(CacheGenerationMethod.VANILLA_PREFILL)
    with pytest.raises((AttributeError, TypeError)):
        spec.implemented = True  # type: ignore[misc]


def test_method_lifecycle_record_is_closed_and_round_trips() -> None:
    lifecycle = MethodLifecycle(
        code_status=MethodCodeStatus.RUNNABLE,
        upstream_reproduction=UpstreamReproductionStatus.REPRODUCED,
        engine_validation=MethodValidationStatus.PASSED,
        live_canary=MethodValidationStatus.PASSED,
        publication_evidence=MethodValidationStatus.PASSED,
    )

    assert MethodLifecycle.from_record(lifecycle.to_record()) == lifecycle
    unsupported = {**lifecycle.to_record(), "future_stage": "passed"}
    with pytest.raises(ValueError, match="unsupported keys"):
        MethodLifecycle.from_record(unsupported)


def test_method_lifecycle_cannot_overstate_runnable_or_evidence_state() -> None:
    with pytest.raises(ValueError, match="implemented must match"):
        MethodSpec(
            method="bad-lifecycle",
            display_name="Bad lifecycle",
            arm_id=DOCUMENT_KV_CACHE_ARM,
            connector_mode=CACHET_CONNECTOR_MODE,
            pre_rope=False,
            selective_recompute=False,
            implemented=False,
            lifecycle=MethodLifecycle(
                code_status=MethodCodeStatus.RUNNABLE,
                upstream_reproduction=UpstreamReproductionStatus.NOT_RECORDED,
            ),
            description="Invalid test fixture.",
        )
    with pytest.raises(ValueError, match="passing live canary"):
        MethodLifecycle(
            code_status=MethodCodeStatus.RUNNABLE,
            upstream_reproduction=UpstreamReproductionStatus.NOT_RECORDED,
            live_canary=MethodValidationStatus.PASSED,
        )
