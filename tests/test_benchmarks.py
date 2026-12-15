from dataclasses import replace

import pytest

from document_kv_cache.benchmarks import (
    BASELINE_PREFILL_ARM,
    BENCHMARK_CACHE_ARTIFACT_PREFIX,
    BENCHMARK_CACHE_PREFIX_CHUNK_ID,
    CACHE_REUSE_ARM,
    DEFAULT_HARDWARE_TARGET,
    DEFAULT_V1_LORA_ID,
    DEFAULT_V1_MODEL_ID,
    FINAL_ANSWER_PARSER_STATUSES,
    HOTPOTQA_SCORER_VERSION,
    MUSIQUE_SCORER_VERSION,
    NIAH_CELL_IDS,
    SUPPORTED_V1_HARDWARE_TARGETS,
    SUPPORTED_V1_DATASETS,
    BenchmarkComparison,
    BenchmarkExample,
    BenchmarkPromptParts,
    BenchmarkSuite,
    DatasetScoreContext,
    DatasetScorer,
    DatasetScorerRegistry,
    FinalAnswerExtraction,
    InferenceMeasurement,
    answer_found,
    baseline_prefill_arm,
    build_cache_prefix_text,
    build_cache_suffix_text,
    build_prefill_prompt,
    build_prompt_parts,
    benchmark_cache_artifact_stem,
    benchmark_cache_document_id,
    benchmark_cache_prefix_segments,
    benchmark_cache_request,
    benchmark_cache_source_document,
    compare_to_baseline,
    dataset_spec,
    document_kv_cache_arm,
    evaluate_v1_benchmark_evidence,
    exact_match,
    extract_single_final_answer,
    final_answer_measurement_metadata,
    format_document_context,
    hotpotqa_official_answer_scores,
    musique_official_answer_scores,
    niah_cell_identity,
    normalize_answer,
    summarize_measurements,
    validate_v1_hardware_target,
    v1_dataset_specs,
)
from document_kv_cache.models import DocumentKVRequest
from document_kv_cache.quality_v2 import (
    QUALITY_V2_PARSER_DIGEST,
    QUALITY_V2_PARSER_ID,
    QUALITY_V2_PARSER_PLUGIN_PATH,
    QUALITY_V2_PARSER_VERSION,
    QUALITY_V2_PROMPT_TEMPLATE_VERSION,
    biography_v3_entity_scores,
    extract_first_final_answer,
    niah_v2_exact_value_scores,
    quality_v2_prompt_parts,
    quality_v2_scorer_registry,
)
from document_kv_cache.workflow import SourceDocument

ANSWER_CUE = "<final_answer>answer</final_answer>"
CHAT_ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n"


def document() -> SourceDocument:
    return SourceDocument.from_texts(
        document_id="doc-1",
        static_text="Ada Lovelace biography",
        chunks={"p1": "Lovelace wrote notes on the Analytical Engine."},
    )


def measurement(
    *,
    arm_id: str,
    dataset: str = "biography",
    ttft: float,
    ttc: float,
    output_text: str = "Ada Lovelace",
    error: str | None = None,
) -> InferenceMeasurement:
    return InferenceMeasurement(
        example_id="example-1",
        dataset=dataset,
        arm_id=arm_id,
        prompt_tokens=100,
        completion_tokens=20,
        ttft_seconds=ttft,
        time_to_completion_seconds=ttc,
        output_text=output_text,
        expected_answer="Ada Lovelace",
        error=error,
    )


def qualityless_measurement(*, arm_id: str, dataset: str = "biography") -> InferenceMeasurement:
    return InferenceMeasurement(
        example_id=f"{dataset}-1",
        dataset=dataset,
        arm_id=arm_id,
        prompt_tokens=100,
        completion_tokens=20,
        ttft_seconds=1.0,
        time_to_completion_seconds=2.0,
        output_text="answer without expected answer",
    )


def test_hotpotqa_official_answer_scorer_matches_pinned_answer_metrics() -> None:
    exact = hotpotqa_official_answer_scores(
        DatasetScoreContext(
            dataset="hotpotqa",
            example_id="exact",
            output_text="The Eiffel, Tower!",
            references=("Eiffel Tower",),
        )
    )
    partial = hotpotqa_official_answer_scores(
        DatasetScoreContext(
            dataset="hotpotqa",
            example_id="partial",
            output_text="Charles Babbage mathematician",
            references=("Charles Babbage",),
        )
    )
    categorical_mismatch = hotpotqa_official_answer_scores(
        DatasetScoreContext(
            dataset="hotpotqa",
            example_id="yes-no",
            output_text="yes indeed",
            references=("yes",),
        )
    )

    assert exact == {"exact_match": 1.0, "f1": 1.0}
    assert partial == {"exact_match": 0.0, "f1": pytest.approx(0.8)}
    assert categorical_mismatch == {"exact_match": 0.0, "f1": 0.0}


def test_default_hotpotqa_scorer_is_pinned_and_publication_approved() -> None:
    scorer = quality_v2_scorer_registry().get("hotpotqa")

    assert scorer.scorer_id == "hotpotqa.official_answer"
    assert scorer.version == (
        f"{HOTPOTQA_SCORER_VERSION}+first_final_answer_v2@{QUALITY_V2_PARSER_DIGEST[:12]}"
    )
    assert scorer.publication_approved is True
    assert scorer.metric_names == ("exact_match", "f1")
    assert scorer.answer_parser_digest == QUALITY_V2_PARSER_DIGEST


def test_default_scorers_are_distinct_closed_publication_contracts() -> None:
    registry = quality_v2_scorer_registry()

    assert registry.get("biography").scorer_id == (
        "cachet.biography_entity_identification"
    )
    assert registry.get("musique").version.startswith(f"{MUSIQUE_SCORER_VERSION}+")
    assert registry.get("niah").metric_names == ("accuracy",)
    for dataset in SUPPORTED_V1_DATASETS:
        scorer = registry.get(dataset)
        assert scorer.publication_approved is True
        assert scorer.plugin_path
        assert scorer.prompt_plugin_path
        assert scorer.prompt_template_version == QUALITY_V2_PROMPT_TEMPLATE_VERSION
        assert scorer.answer_parser_digest == QUALITY_V2_PARSER_DIGEST


@pytest.mark.parametrize(
    ("prediction", "reference", "expected"),
    [
        (" The   The. ", "the the", 1.0),
        ("The The", "The", 0.0),
        ("D'ANGELO.", "D'Angelo", 1.0),
        ("DAngelo", "D'Angelo", 0.0),
        ("JEAN-LUC", "Jean-Luc", 1.0),
        ("Jean Luc", "Jean-Luc", 0.0),
        ("Ａｄａ　Ｌｏｖｅｌａｃｅ", "Ada Lovelace", 1.0),
    ],
)
def test_biography_title_em_preserves_name_significant_articles_and_punctuation(
    prediction,
    reference,
    expected,
) -> None:
    score = biography_v3_entity_scores(
        DatasetScoreContext(
            dataset="biography",
            example_id="person",
            output_text=prediction,
            references=(reference,),
        )
    )

    assert score == {"exact_match": expected}


def test_biography_title_em_preserves_punctuation_only_entity_names() -> None:
    score = biography_v3_entity_scores(
        DatasetScoreContext(
            dataset="biography",
            example_id="punctuation-entity",
            output_text="!!!",
            references=("!!!",),
        )
    )

    assert score == {"exact_match": 1.0}


@pytest.mark.parametrize(
    ("raw_output", "answer"),
    [
        ("<final_answer>Paris</final_answer>", "Paris"),
        ("  <final_answer> Paris </final_answer>\n", "Paris"),
        ("Paris", None),
        ("prefix <final_answer>Paris</final_answer>", None),
        ("<final_answer><final_answer format=short>Paris</final_answer>", None),
        ("<final_answer></final_answer>", None),
        ("<final_answer>Paris</final_answer><final_answer>Lyon</final_answer>", None),
    ],
)
def test_strict_format_check_accepts_only_one_whole_output_block(
    raw_output, answer
) -> None:
    assert extract_single_final_answer(raw_output) == answer


def test_final_answer_parser_statuses_are_closed_and_validity_bound() -> None:
    identity = {
        "parser_id": QUALITY_V2_PARSER_ID,
        "parser_version": QUALITY_V2_PARSER_VERSION,
        "parser_plugin_path": QUALITY_V2_PARSER_PLUGIN_PATH,
        "parser_digest": QUALITY_V2_PARSER_DIGEST,
    }
    assert FINAL_ANSWER_PARSER_STATUSES == (
        "ok",
        "missing_block",
        "multiple_or_malformed_blocks",
        "empty_answer",
    )

    with pytest.raises(ValueError, match="outside the frozen"):
        FinalAnswerExtraction("answer", "", False, "unreviewed_status", **identity)
    with pytest.raises(ValueError, match="validity must be true exactly"):
        FinalAnswerExtraction("answer", "", False, "ok", **identity)
    with pytest.raises(ValueError, match="validity must be true exactly"):
        FinalAnswerExtraction("answer", "answer", True, "missing_block", **identity)
    with pytest.raises(TypeError):
        FinalAnswerExtraction("answer", "answer", True, "ok")  # type: ignore[call-arg]


def test_musique_answer_port_matches_official_alias_and_token_fixtures() -> None:
    alias_exact = musique_official_answer_scores(
        DatasetScoreContext(
            dataset="musique",
            example_id="alias",
            output_text="NYC",
            references=("New York City", "NYC"),
        )
    )
    partial = musique_official_answer_scores(
        DatasetScoreContext(
            dataset="musique",
            example_id="partial",
            output_text="Charles Babbage mathematician",
            references=("Charles Babbage",),
        )
    )
    normalized_empty = musique_official_answer_scores(
        DatasetScoreContext(
            dataset="musique",
            example_id="empty",
            output_text="the",
            references=("a",),
        )
    )

    assert alias_exact == {"answer_em": 1.0, "answer_f1": 1.0}
    assert partial == {"answer_em": 0.0, "answer_f1": pytest.approx(0.8)}
    assert normalized_empty == {"answer_em": 1.0, "answer_f1": 1.0}


def test_niah_exact_value_is_case_sensitive_and_grid_is_closed() -> None:
    cell_id = niah_cell_identity(16384, 0.5)
    exact = niah_v2_exact_value_scores(
        DatasetScoreContext(
            dataset="niah",
            example_id="needle",
            output_text="cachet-needle-7",
            references=("cachet-needle-7",),
            metadata={"niah_cell_id": cell_id},
        )
    )
    wrong_case = niah_v2_exact_value_scores(
        DatasetScoreContext(
            dataset="niah",
            example_id="needle",
            output_text="CACHET-NEEDLE-7",
            references=("cachet-needle-7",),
            metadata={"niah_cell_id": cell_id},
        )
    )

    assert exact == {"accuracy": 1.0}
    assert wrong_case == {"accuracy": 0.0}
    assert len(NIAH_CELL_IDS) == 9
    assert cell_id == "niah-16k-depth-50"
    with pytest.raises(ValueError, match="8192"):
        niah_cell_identity(4096, 0.5)


def test_benchmark_suite_defaults_to_v1_contract():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
        expected_answer="Ada Lovelace",
    )
    suite = BenchmarkSuite(suite_id="v1", examples=(example,))

    assert suite.model_id == DEFAULT_V1_MODEL_ID
    assert suite.hardware_target == DEFAULT_HARDWARE_TARGET
    assert DEFAULT_HARDWARE_TARGET == "aws-g6-l4"
    assert SUPPORTED_V1_HARDWARE_TARGETS == ("aws-g6-l4", "aws-g5-a10g", "aws-g6e-l40s")
    validate_v1_hardware_target("aws-g6-l4")
    validate_v1_hardware_target("aws-g5-a10g")
    validate_v1_hardware_target("aws-g6e-l40s")
    assert validate_v1_hardware_target.__module__ == "document_kv_cache.benchmarks"
    with pytest.raises(ValueError, match="Unsupported V1 hardware target"):
        validate_v1_hardware_target("aws-g5")
    with pytest.raises(ValueError, match="Unsupported V1 hardware target"):
        validate_v1_hardware_target("aws-g6e")
    assert suite.datasets == SUPPORTED_V1_DATASETS
    assert baseline_prefill_arm().uses_cache is False
    assert document_kv_cache_arm().uses_cache is True
    assert document_kv_cache_arm().arm_id == CACHE_REUSE_ARM


def test_benchmark_example_validates_identity_documents_query_and_metadata():
    source_document = document()
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=[source_document],
        query="Who wrote notes on the Analytical Engine?",
        expected_answer="Ada Lovelace",
        metadata={"split": "dev"},
    )

    assert example.documents == (source_document,)
    assert example.metadata == {"split": "dev"}

    with pytest.raises(ValueError, match="example_id must be non-empty"):
        BenchmarkExample(
            example_id="",
            dataset="biography",
            documents=(source_document,),
            query="Question?",
        )
    with pytest.raises(ValueError, match="query must be non-empty"):
        BenchmarkExample(
            example_id="bio-1",
            dataset="biography",
            documents=(source_document,),
            query="",
        )
    with pytest.raises(ValueError, match="expected_answer must be non-empty"):
        BenchmarkExample(
            example_id="bio-1",
            dataset="biography",
            documents=(source_document,),
            query="Question?",
            expected_answer="",
        )
    with pytest.raises(ValueError, match="documents must include"):
        BenchmarkExample(example_id="bio-1", dataset="biography", documents=(), query="Question?")
    with pytest.raises(TypeError, match=r"documents\[0\]"):
        BenchmarkExample(
            example_id="bio-1",
            dataset="biography",
            documents=("not-a-document",),
            query="Question?",
        )
    with pytest.raises(TypeError, match="metadata must be a mapping"):
        BenchmarkExample(
            example_id="bio-1",
            dataset="biography",
            documents=(source_document,),
            query="Question?",
            metadata=(),
        )
    with pytest.raises(ValueError, match="metadata keys"):
        BenchmarkExample(
            example_id="bio-1",
            dataset="biography",
            documents=(source_document,),
            query="Question?",
            metadata={"": "dev"},
        )
    with pytest.raises(ValueError, match="metadata.split"):
        BenchmarkExample(
            example_id="bio-1",
            dataset="biography",
            documents=(source_document,),
            query="Question?",
            metadata={"split": 1},
        )


def test_benchmark_suite_validates_identity_examples_and_datasets():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
    )
    suite = BenchmarkSuite(suite_id="v1", examples=[example], datasets=["biography"])
    hotpotqa_example = BenchmarkExample(
        example_id="bio-1",
        dataset="hotpotqa",
        documents=(document(),),
        query="Which dataset reuses this local id?",
    )
    cross_dataset_suite = BenchmarkSuite(
        suite_id="v1-cross-dataset-ids",
        examples=(example, hotpotqa_example),
        datasets=("biography", "hotpotqa"),
    )

    assert suite.examples == (example,)
    assert suite.datasets == ("biography",)
    assert cross_dataset_suite.examples == (example, hotpotqa_example)

    with pytest.raises(ValueError, match="suite_id must be non-empty"):
        BenchmarkSuite(suite_id="", examples=(example,))
    with pytest.raises(ValueError, match="model_id must be non-empty"):
        BenchmarkSuite(suite_id="v1", examples=(example,), model_id="")
    with pytest.raises(ValueError, match="hardware_target must be non-empty"):
        BenchmarkSuite(suite_id="v1", examples=(example,), hardware_target="")
    generalized = BenchmarkSuite(
        suite_id="generalized",
        examples=(example,),
        datasets=("biography",),
        hardware_target="aws-g6e",
    )
    assert generalized.hardware_target == "aws-g6e"
    with pytest.raises(ValueError, match="examples must include"):
        BenchmarkSuite(suite_id="v1", examples=())
    with pytest.raises(TypeError, match=r"examples\[0\]"):
        BenchmarkSuite(suite_id="v1", examples=("not-an-example",))
    duplicate_example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Duplicate?",
    )
    with pytest.raises(ValueError, match="duplicate dataset/example ids: biography:bio-1"):
        BenchmarkSuite(
            suite_id="v1",
            examples=(example, duplicate_example),
            datasets=("biography",),
        )
    with pytest.raises(ValueError, match="datasets must include"):
        BenchmarkSuite(suite_id="v1", examples=(example,), datasets=())
    with pytest.raises(ValueError, match="duplicate dataset ids: biography"):
        BenchmarkSuite(suite_id="v1", examples=(example,), datasets=("biography", "biography"))


def test_inference_measurement_validates_traceability_output_and_metadata():
    measurement_record = InferenceMeasurement(
        example_id="bio-1",
        dataset="biography",
        arm_id="baseline_prefill",
        prompt_tokens=100,
        completion_tokens=20,
        ttft_seconds=1.0,
        time_to_completion_seconds=2.0,
        output_text="Ada Lovelace",
        expected_answer="Ada Lovelace",
        metadata={"prompt_token_source": "usage"},
    )

    assert measurement_record.metadata == {"prompt_token_source": "usage"}

    base_kwargs = {
        "example_id": "bio-1",
        "dataset": "biography",
        "arm_id": "baseline_prefill",
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "ttft_seconds": 1.0,
        "time_to_completion_seconds": 2.0,
        "output_text": "Ada Lovelace",
    }
    with pytest.raises(ValueError, match="example_id must be non-empty"):
        InferenceMeasurement(**{**base_kwargs, "example_id": ""})
    with pytest.raises(ValueError, match="arm_id must be non-empty"):
        InferenceMeasurement(**{**base_kwargs, "arm_id": ""})
    with pytest.raises(ValueError, match="output_text must be a string"):
        InferenceMeasurement(**{**base_kwargs, "output_text": object()})
    with pytest.raises(ValueError, match="expected_answer must be non-empty"):
        InferenceMeasurement(**{**base_kwargs, "expected_answer": ""})
    with pytest.raises(ValueError, match="error must be non-empty"):
        InferenceMeasurement(**{**base_kwargs, "error": ""})
    with pytest.raises(TypeError, match="metadata must be a mapping"):
        InferenceMeasurement(**{**base_kwargs, "metadata": ()})
    with pytest.raises(ValueError, match="metadata.token_source"):
        InferenceMeasurement(**{**base_kwargs, "metadata": {"token_source": 1}})


def test_v1_dataset_specs_cover_all_supported_datasets():
    specs = v1_dataset_specs()

    assert tuple(spec.dataset for spec in specs) == SUPPORTED_V1_DATASETS
    assert dataset_spec("hotpotqa").display_name == "HotpotQA"
    assert dataset_spec("niah").answer_instruction.startswith("Return the exact needle")


@pytest.mark.parametrize("dataset", SUPPORTED_V1_DATASETS)
def test_every_default_prompt_requires_exactly_one_final_answer_block(dataset) -> None:
    example = BenchmarkExample(
        example_id=f"{dataset}-answer-contract",
        dataset=dataset,
        documents=(document(),),
        query="What is the answer?",
        expected_answer="Ada Lovelace",
        metadata=(
            {"niah_cell_id": "niah-8k-depth-10"}
            if dataset == "niah"
            else {}
        ),
    )

    parts = build_prompt_parts(
        example,
        scorer=quality_v2_scorer_registry().get(dataset),
    )

    assert build_prompt_parts(example) == parts
    assert "exactly one non-empty block" in parts.system_prompt
    assert ANSWER_CUE in parts.system_prompt
    assert parts.user_prompt.endswith(
        f"Required response form: {ANSWER_CUE}{CHAT_ASSISTANT_OPEN}"
    )


def test_prompt_parts_split_prefill_context_from_cache_suffix():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
        expected_answer="Ada Lovelace",
    )

    parts = build_prompt_parts(example)

    assert isinstance(parts, BenchmarkPromptParts)
    assert parts.system_prompt.startswith("<|im_start|>user\nBenchmark: Biography")
    assert "Ada Lovelace biography" in parts.document_context
    assert "Question: Who wrote notes on the Analytical Engine?" in parts.user_prompt
    assert parts.user_prompt.endswith(ANSWER_CUE + CHAT_ASSISTANT_OPEN)

    assert build_prefill_prompt(example) == parts.prefill_prompt
    assert build_cache_prefix_text(example) == parts.cache_prefix_text
    assert build_cache_suffix_text(example) == parts.cache_suffix_text
    assert parts.cache_prefix_text + parts.cache_suffix_text == parts.prefill_prompt
    assert parts.cache_prefix_text.endswith("\n\n")
    assert not parts.cache_suffix_text.startswith("\n")
    assert "Ada Lovelace biography" in parts.prefill_prompt
    assert "Ada Lovelace biography" in parts.cache_prefix_text
    assert "Ada Lovelace biography" not in parts.cache_suffix_text
    assert parts.prefill_prompt.endswith(CHAT_ASSISTANT_OPEN)
    assert parts.cache_suffix_text.endswith(CHAT_ASSISTANT_OPEN)


def test_prompt_parts_system_prompt_position_end_moves_guidance_out_of_cache():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
        expected_answer="Ada Lovelace",
    )

    parts = replace(build_prompt_parts(example), system_prompt_position="end")

    assert parts.system_prompt_position == "end"
    # With the guidance at the end, the cached prefix is the document context only, and
    # the system guidance moves into the online-computed suffix (recomputed with full
    # attention over the injected document KV).
    assert "Ada Lovelace biography" in parts.cache_prefix_text
    assert parts.system_prompt not in parts.cache_prefix_text
    assert parts.system_prompt in parts.cache_suffix_text
    assert parts.cache_prefix_text.endswith("\n\n")
    assert parts.cache_suffix_text.startswith(parts.system_prompt)
    # Invariant preserved: cached prefix + online suffix reconstructs the logical prompt.
    assert parts.cache_prefix_text + parts.cache_suffix_text == parts.prefill_prompt
    # Documents now precede the guidance in the assembled prompt.
    assert parts.prefill_prompt.index("Ada Lovelace biography") < parts.prefill_prompt.index(
        parts.system_prompt
    )
    assert parts.prefill_prompt.endswith(CHAT_ASSISTANT_OPEN)


def test_benchmark_cache_source_document_contains_exact_cache_prefix():
    example = BenchmarkExample(
        example_id="Bio Example/1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
        expected_answer="Ada Lovelace",
    )

    source_document = benchmark_cache_source_document(example)
    chunk = source_document.chunks[0]
    stem = benchmark_cache_artifact_stem(example)

    assert stem == benchmark_cache_document_id(example)
    assert stem.startswith(f"{BENCHMARK_CACHE_ARTIFACT_PREFIX}-biography-bio-example-1-")
    assert "|" not in stem
    assert source_document.document_id == stem
    assert source_document.metadata == {
        "cachet.benchmark.dataset": "biography",
        "cachet.benchmark.example_id": "Bio Example/1",
        "cachet.benchmark.role": "cache_prefix",
    }
    assert chunk.chunk_id == BENCHMARK_CACHE_PREFIX_CHUNK_ID
    assert chunk.text == build_cache_prefix_text(example)
    assert chunk.metadata == {
        "cachet.benchmark.prompt_part": "system_prompt_and_document_context",
    }


def multi_document_example(*, document_count: int = 8, dataset: str = "hotpotqa") -> BenchmarkExample:
    documents = tuple(
        SourceDocument.from_texts(
            document_id=f"doc-{index}",
            chunks={f"p{index}": f"Passage {index} discusses subject number {index}."},
            metadata={"title": f"Title {index}"},
        )
        for index in range(document_count)
    )
    return BenchmarkExample(
        example_id="multi-doc-1",
        dataset=dataset,
        documents=documents,
        query="Which document discusses subject number 3?",
        expected_answer="Passage 3",
    )


def test_benchmark_cache_prefix_segments_tile_prefix_into_one_chunk_per_document():
    example = multi_document_example(document_count=8)

    segments = benchmark_cache_prefix_segments(example)

    assert len(segments) == 8
    assert "".join(text for _chunk_id, text in segments) == build_cache_prefix_text(example)
    assert [chunk_id for chunk_id, _text in segments] == [
        f"{BENCHMARK_CACHE_PREFIX_CHUNK_ID}-{index}" for index in range(8)
    ]

    source_document = benchmark_cache_source_document(example, segment_per_document=True)
    request = benchmark_cache_request(example, segment_per_document=True)
    source_chunk_ids = tuple(chunk.chunk_id for chunk in source_document.chunks)

    assert source_chunk_ids == tuple(chunk_id for chunk_id, _text in segments)
    assert request.document_chunks == {source_document.document_id: source_chunk_ids}
    assert request.include_static is False


def test_benchmark_cache_source_document_defaults_to_single_prefix_chunk():
    example = multi_document_example(document_count=8)

    single = benchmark_cache_source_document(example)

    assert tuple(chunk.chunk_id for chunk in single.chunks) == (BENCHMARK_CACHE_PREFIX_CHUNK_ID,)
    assert single.chunks[0].text == build_cache_prefix_text(example)
    assert benchmark_cache_request(example).document_chunks == {
        single.document_id: (BENCHMARK_CACHE_PREFIX_CHUNK_ID,),
    }


def test_benchmark_cache_request_selects_synthetic_prefix_document():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
    )

    request = benchmark_cache_request(example)

    assert isinstance(request, DocumentKVRequest)
    assert request.request_id == benchmark_cache_artifact_stem(example)
    assert request.task_id == "v1-benchmark-biography"
    assert request.model_id == DEFAULT_V1_MODEL_ID
    assert request.lora_id == DEFAULT_V1_LORA_ID
    assert request.prompt_template_version == QUALITY_V2_PROMPT_TEMPLATE_VERSION
    assert request.include_static is False
    assert request.document_chunks == {
        benchmark_cache_document_id(example): (BENCHMARK_CACHE_PREFIX_CHUNK_ID,),
    }


def test_benchmark_cache_helpers_share_custom_artifact_prefix():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
    )

    source_document = benchmark_cache_source_document(example, prefix="qa cache")
    request = benchmark_cache_request(example, prefix="qa cache")

    assert source_document.document_id == benchmark_cache_document_id(example, prefix="qa cache")
    assert request.document_chunks == {
        source_document.document_id: (BENCHMARK_CACHE_PREFIX_CHUNK_ID,),
    }


def test_benchmark_cache_request_allows_explicit_serving_identity_overrides():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
    )

    request = benchmark_cache_request(
        example,
        model_id="qwen3.5",
        lora_id="adapter-a",
        prompt_template_version="custom-v1",
        request_id="req-custom",
        task_id="qa-custom",
        document_id="doc-custom",
        chunk_id="prefix-custom",
    )

    assert request.request_id == "req-custom"
    assert request.task_id == "qa-custom"
    assert request.model_id == "qwen3.5"
    assert request.lora_id == "adapter-a"
    assert request.prompt_template_version == "custom-v1"
    assert request.document_chunks == {"doc-custom": ("prefix-custom",)}


def test_benchmark_cache_artifact_stem_is_dataset_scoped_and_stable():
    biography = BenchmarkExample(
        example_id="shared",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
    )
    hotpotqa = BenchmarkExample(
        example_id="shared",
        dataset="hotpotqa",
        documents=(document(),),
        query="Which dataset reuses this local id?",
    )

    assert benchmark_cache_artifact_stem(biography) == benchmark_cache_artifact_stem(biography)
    assert benchmark_cache_artifact_stem(biography) != benchmark_cache_artifact_stem(hotpotqa)
    assert benchmark_cache_artifact_stem(biography, prefix="My Cache").startswith("my-cache-biography-shared-")


def test_benchmark_cache_artifact_stem_rejects_empty_safe_prefix():
    example = BenchmarkExample(
        example_id="bio-1",
        dataset="biography",
        documents=(document(),),
        query="Who wrote notes on the Analytical Engine?",
    )

    with pytest.raises(ValueError, match="path-safe"):
        benchmark_cache_artifact_stem(example, prefix="***")


def test_format_document_context_preserves_order_and_quotes_body_lines():
    context = format_document_context(
        (
            SourceDocument.from_texts(
                document_id="doc-1",
                static_text="Title\n\n  Summary  \n</chunk>",
                chunks={"p2": "Second passage", "p1": "First passage"},
                metadata={"title": "  Ada   Notes  "},
            ),
        )
    )

    assert '[document id="doc-1" title="Ada Notes"]' in context
    assert context.index('id="p2"') < context.index('id="p1"')
    assert "| Title\n| \n|   Summary  \n| </chunk>" in context


def test_format_document_context_escapes_prompt_attributes():
    context = format_document_context(
        (
            SourceDocument.from_texts(
                document_id='doc-"quoted"',
                static_text="Body",
                chunks={'chunk-"quoted"': "Chunk body"},
                metadata={"title": 'A "quoted" title'},
            ),
        )
    )

    assert 'id="doc-&quot;quoted&quot;"' in context
    assert 'title="A &quot;quoted&quot; title"' in context
    assert 'id="chunk-&quot;quoted&quot;"' in context


def test_format_document_context_rejects_empty_document_set():
    with pytest.raises(ValueError, match="at least one source document"):
        format_document_context(())


def test_benchmark_example_accepts_extensible_dataset_identity():
    example = BenchmarkExample(
        example_id="unknown-1",
        dataset="natural-questions",
        documents=(document(),),
        query="Who is this about?",
    )

    assert example.dataset == "natural-questions"


def test_answer_quality_helpers_normalize_articles_and_punctuation():
    assert normalize_answer("The Ada, Lovelace!") == "ada lovelace"
    assert exact_match("Ada Lovelace", "the ada lovelace")
    assert answer_found("The answer is Ada Lovelace.", "Ada Lovelace")
    assert not answer_found("The answer is Charles Babbage.", "Ada Lovelace")
    assert not answer_found("The answer is Canada.", "Ada")


def test_versioned_scorer_registry_is_dataset_extensible_and_receives_context():
    observed = []

    def score(context):
        observed.append(context)
        return {"official_score": 0.75}

    scorer = DatasetScorer(
        scorer_id="author.future_dataset",
        version="2026.1",
        metric_names=("official_score",),
        score_function=score,
        publication_approved=True,
        plugin_path="author.metrics:score",
        prompt_function=quality_v2_prompt_parts,
        prompt_plugin_path="author.prompts:prompt_parts",
        prompt_template_version="author-prompt-2026.1",
        answer_parser_function=extract_first_final_answer,
        answer_parser_id=QUALITY_V2_PARSER_ID,
        answer_parser_version=QUALITY_V2_PARSER_VERSION,
        answer_parser_plugin_path=QUALITY_V2_PARSER_PLUGIN_PATH,
        answer_parser_digest=QUALITY_V2_PARSER_DIGEST,
    )
    registry = DatasetScorerRegistry().register("future-dataset", scorer)
    context = DatasetScoreContext(
        dataset="future-dataset",
        example_id="example-1",
        output_text="answer",
        references=("answer", "alternate"),
        metadata={"split": "test"},
    )

    assert registry.get("future-dataset").score(context) == {"official_score": 0.75}
    assert observed == [context]
    assert registry.identities(("future-dataset",)) == (
        ("future-dataset", "author.future_dataset@2026.1", True),
    )


def test_publication_approved_scorers_must_declare_their_prompt_and_parser():
    declared = {
        "prompt_function": quality_v2_prompt_parts,
        "prompt_plugin_path": "author.prompts:prompt_parts",
        "prompt_template_version": "author-prompt-2026.1",
        "answer_parser_function": extract_first_final_answer,
        "answer_parser_id": QUALITY_V2_PARSER_ID,
        "answer_parser_version": QUALITY_V2_PARSER_VERSION,
        "answer_parser_plugin_path": QUALITY_V2_PARSER_PLUGIN_PATH,
        "answer_parser_digest": QUALITY_V2_PARSER_DIGEST,
    }

    def approved(**overrides):
        return DatasetScorer(
            scorer_id="author.future_dataset",
            version="2026.1",
            metric_names=("official_score",),
            score_function=lambda _context: {"official_score": 1.0},
            publication_approved=True,
            plugin_path="author.metrics:score",
            **{**declared, **overrides},
        )

    assert approved().answer_parser_digest == QUALITY_V2_PARSER_DIGEST
    with pytest.raises(ValueError, match="versioned prompt_function"):
        approved(
            prompt_function=None,
            prompt_plugin_path="",
            prompt_template_version="",
        )
    with pytest.raises(ValueError, match="versioned answer_parser_function"):
        approved(
            answer_parser_function=None,
            answer_parser_id="",
            answer_parser_version="",
            answer_parser_plugin_path="",
            answer_parser_digest="",
        )
    with pytest.raises(ValueError, match="answer_parser_digest"):
        approved(answer_parser_digest="")


def test_score_output_scores_the_answer_the_declared_parser_extracts():
    scorer = quality_v2_scorer_registry().get("hotpotqa")

    def scored(output_text):
        extraction, scores = scorer.score_output(
            DatasetScoreContext(
                dataset="hotpotqa",
                example_id="hotpotqa-1",
                output_text=output_text,
                references=("Ada Lovelace",),
            )
        )
        return extraction, dict(scores)

    extraction, scores = scored("Thinking. <final_answer>Ada Lovelace</final_answer>")
    assert extraction == extract_first_final_answer(
        "Thinking. <final_answer>Ada Lovelace</final_answer>"
    )
    assert scores == {"exact_match": 1.0, "f1": 1.0}
    assert scored("<final_answer>Charles Babbage</final_answer> Ada Lovelace")[1] == {
        "exact_match": 0.0,
        "f1": 0.0,
    }
    extraction, scores = scored("Ada Lovelace")
    assert extraction.status == "missing_block"
    assert scores == {"exact_match": 0.0, "f1": 0.0}


def test_score_output_scores_the_raw_output_of_a_scorer_without_a_parser():
    scorer = DatasetScorer(
        scorer_id="author.future_dataset",
        version="2026.1",
        metric_names=("official_score",),
        score_function=lambda context: {"official_score": float(context.output_text == "raw")},
    )

    extraction, scores = scorer.score_output(
        DatasetScoreContext(
            dataset="future-dataset",
            example_id="example-1",
            output_text="raw",
            references=("raw",),
        )
    )

    assert extraction is None
    assert scores == {"official_score": 1.0}


@pytest.mark.parametrize(
    ("output_text", "expected_labels"),
    [
        ("<final_answer>Ada Lovelace</final_answer>", (True, True)),
        ("<final_answer>Countess Ada Lovelace</final_answer>", (False, True)),
        ("<final_answer>Charles Babbage</final_answer> Ada Lovelace", (False, False)),
        ("Ada Lovelace", (False, False)),
    ],
)
def test_measurement_labels_compare_the_extracted_final_answer(output_text, expected_labels):
    measurement = InferenceMeasurement(
        example_id="musique-1",
        dataset="musique",
        arm_id=BASELINE_PREFILL_ARM,
        prompt_tokens=8,
        completion_tokens=4,
        ttft_seconds=0.1,
        time_to_completion_seconds=0.2,
        output_text=output_text,
        expected_answer="Ada Lovelace",
        metadata=final_answer_measurement_metadata(extract_first_final_answer(output_text)),
    )

    assert (measurement.exact_match, measurement.answer_found) == expected_labels


def test_summarize_measurements_computes_latency_quality_and_errors():
    rows = summarize_measurements(
        [
            measurement(arm_id="baseline_prefill", ttft=10.0, ttc=30.0),
            measurement(arm_id="baseline_prefill", ttft=20.0, ttc=40.0, output_text="Charles Babbage"),
            measurement(arm_id="baseline_prefill", ttft=0.0, ttc=0.0, error="timeout"),
            measurement(arm_id="document_kv_cache", ttft=2.0, ttc=8.0),
            measurement(arm_id="document_kv_cache", ttft=4.0, ttc=12.0),
        ]
    )
    by_arm = {row.arm_id: row for row in rows}

    baseline = by_arm["baseline_prefill"]
    cache = by_arm["document_kv_cache"]

    assert baseline.requests == 3
    assert baseline.errors == 1
    assert baseline.ttft.count == 2
    assert baseline.ttft.p50 == pytest.approx(15.0)
    assert baseline.ttft.p95 == pytest.approx(19.5)
    assert baseline.exact_match_rate == pytest.approx(0.5)
    assert baseline.answer_found_rate == pytest.approx(0.5)
    assert baseline.output_tokens_per_second == pytest.approx(40 / 40)

    assert cache.errors == 0
    assert cache.prompt_tokens_mean == pytest.approx(100.0)
    assert cache.completion_tokens_mean == pytest.approx(20.0)
    assert cache.time_to_completion.p50 == pytest.approx(10.0)
    assert cache.answer_found_rate == pytest.approx(1.0)


def test_compare_to_baseline_reports_speedups_and_quality_deltas():
    rows = summarize_measurements(
        [
            measurement(arm_id="baseline_prefill", ttft=10.0, ttc=30.0, output_text="Charles Babbage"),
            measurement(arm_id="document_kv_cache", ttft=2.0, ttc=10.0),
        ]
    )

    comparison = compare_to_baseline(rows)[0]

    assert comparison.dataset == "biography"
    assert comparison.ttft_speedup == pytest.approx(5.0)
    assert comparison.time_to_completion_speedup == pytest.approx(3.0)
    assert comparison.exact_match_delta == pytest.approx(1.0)
    assert comparison.answer_found_delta == pytest.approx(1.0)


def test_all_error_groups_are_not_latency_comparable():
    rows = summarize_measurements(
        [
            measurement(arm_id="baseline_prefill", ttft=1.0, ttc=1.0, error="timeout"),
            measurement(arm_id="document_kv_cache", ttft=2.0, ttc=2.0, error="timeout"),
        ]
    )
    baseline = next(row for row in rows if row.arm_id == "baseline_prefill")
    comparison = compare_to_baseline(rows)[0]

    assert baseline.requests == 1
    assert baseline.errors == 1
    assert baseline.prompt_tokens_mean is None
    assert baseline.ttft.count == 0
    assert baseline.ttft.p50 is None
    assert baseline.output_tokens_per_second is None
    assert comparison.ttft_speedup is None
    assert comparison.time_to_completion_speedup is None


def test_evaluate_v1_benchmark_evidence_accepts_complete_v1_result():
    measurements = []
    for dataset in SUPPORTED_V1_DATASETS:
        measurements.extend(
            [
                measurement(arm_id="baseline_prefill", dataset=dataset, ttft=10.0, ttc=20.0),
                measurement(arm_id="document_kv_cache", dataset=dataset, ttft=2.0, ttc=8.0),
            ]
        )
    rows = summarize_measurements(measurements)
    comparisons = compare_to_baseline(rows)

    evidence = evaluate_v1_benchmark_evidence(rows, comparisons)

    assert evidence.ok
    assert evidence.required_datasets == SUPPORTED_V1_DATASETS
    assert evidence.missing_report_rows == ()
    assert evidence.missing_comparisons == ()
    assert evidence.comparisons_without_metrics == ()
    assert evidence.rows_without_latency == ()
    assert evidence.rows_without_quality == ()
    assert evidence.unexpected_arms == ()
    assert evidence.issues == ()


def test_evaluate_v1_benchmark_evidence_reports_partial_or_qualityless_runs():
    rows = summarize_measurements(
        [
            qualityless_measurement(arm_id="baseline_prefill"),
            measurement(arm_id="document_kv_cache", ttft=2.0, ttc=8.0),
        ]
    )
    comparisons = compare_to_baseline(rows)

    evidence = evaluate_v1_benchmark_evidence(rows, comparisons)

    assert not evidence.ok
    assert "biography:baseline_prefill" in evidence.rows_without_quality
    assert "hotpotqa:baseline_prefill" in evidence.missing_report_rows
    assert "hotpotqa:document_kv_cache" in evidence.missing_report_rows
    assert "hotpotqa" in evidence.missing_comparisons
    assert any(issue.startswith("missing report rows:") for issue in evidence.issues)
    assert any(issue.startswith("rows without quality evidence:") for issue in evidence.issues)


def test_evaluate_v1_benchmark_evidence_rejects_comparisons_without_metrics():
    measurements = []
    for dataset in SUPPORTED_V1_DATASETS:
        measurements.extend(
            [
                measurement(arm_id=BASELINE_PREFILL_ARM, dataset=dataset, ttft=10.0, ttc=20.0),
                measurement(arm_id=CACHE_REUSE_ARM, dataset=dataset, ttft=2.0, ttc=8.0),
            ]
        )
    rows = summarize_measurements(measurements)
    comparisons = tuple(
        BenchmarkComparison(
            dataset=dataset,
            baseline_arm_id=BASELINE_PREFILL_ARM,
            cache_arm_id=CACHE_REUSE_ARM,
            ttft_speedup=None,
            time_to_completion_speedup=None,
            exact_match_delta=None,
            answer_found_delta=None,
        )
        for dataset in SUPPORTED_V1_DATASETS
    )

    evidence = evaluate_v1_benchmark_evidence(rows, comparisons)

    assert not evidence.ok
    assert evidence.missing_report_rows == ()
    assert evidence.missing_comparisons == ()
    assert evidence.comparisons_without_metrics == SUPPORTED_V1_DATASETS
    assert any(issue.startswith("comparisons without speedup") for issue in evidence.issues)


def test_evaluate_v1_benchmark_evidence_reports_duplicate_identities():
    rows = summarize_measurements(
        [
            measurement(arm_id=BASELINE_PREFILL_ARM, dataset="biography", ttft=10.0, ttc=20.0),
            measurement(arm_id=CACHE_REUSE_ARM, dataset="biography", ttft=2.0, ttc=8.0),
        ]
    )
    duplicate_baseline = rows[0]
    comparisons = compare_to_baseline(rows)
    duplicate_comparison = comparisons[0]

    evidence = evaluate_v1_benchmark_evidence(
        (*rows, duplicate_baseline),
        (*comparisons, duplicate_comparison),
        required_datasets=("biography", "biography"),
    )

    assert not evidence.ok
    assert evidence.duplicate_required_datasets == ("biography",)
    assert evidence.duplicate_report_rows == ("biography:baseline_prefill",)
    assert evidence.duplicate_comparisons == ("biography:baseline_prefill->document_kv_cache",)
    assert "duplicate required datasets: biography" in evidence.issues
    assert "duplicate report rows: biography:baseline_prefill" in evidence.issues
    assert "duplicate comparisons: biography:baseline_prefill->document_kv_cache" in evidence.issues


def test_evaluate_v1_benchmark_evidence_reports_unexpected_arms():
    measurements = []
    for dataset in SUPPORTED_V1_DATASETS:
        measurements.extend(
            [
                measurement(arm_id=BASELINE_PREFILL_ARM, dataset=dataset, ttft=10.0, ttc=20.0),
                measurement(arm_id=CACHE_REUSE_ARM, dataset=dataset, ttft=2.0, ttc=8.0),
            ]
        )
    measurements.append(measurement(arm_id="experimental_cache", dataset="biography", ttft=1.0, ttc=4.0))
    rows = summarize_measurements(measurements)
    comparisons = (
        *compare_to_baseline(rows),
        BenchmarkComparison(
            dataset="biography",
            baseline_arm_id=BASELINE_PREFILL_ARM,
            cache_arm_id="experimental_cache",
            ttft_speedup=10.0,
            time_to_completion_speedup=5.0,
            exact_match_delta=0.0,
            answer_found_delta=0.0,
        ),
    )

    evidence = evaluate_v1_benchmark_evidence(rows, comparisons)

    assert not evidence.ok
    assert evidence.unexpected_arms == ("experimental_cache",)
    assert "unexpected arms: experimental_cache" in evidence.issues


def test_measurements_validate_latency_values():
    with pytest.raises(ValueError, match="ttft_seconds"):
        measurement(arm_id="baseline_prefill", ttft=-1.0, ttc=1.0)
    with pytest.raises(ValueError, match="time_to_completion_seconds"):
        measurement(arm_id="baseline_prefill", ttft=2.0, ttc=1.0)


@pytest.mark.parametrize("bad_latency", (float("nan"), float("inf"), True))
def test_measurements_reject_non_finite_and_boolean_latency_values(bad_latency):
    with pytest.raises(ValueError, match="ttft_seconds must be a non-negative finite number"):
        measurement(arm_id="baseline_prefill", ttft=bad_latency, ttc=2.0)

    with pytest.raises(ValueError, match="time_to_completion_seconds must be a non-negative finite number"):
        measurement(arm_id="baseline_prefill", ttft=1.0, ttc=bad_latency)


@pytest.mark.parametrize("bad_tokens", (-1, 1.5, True))
def test_measurements_reject_non_integer_token_counts(bad_tokens):
    with pytest.raises(ValueError, match="prompt_tokens must be a non-negative integer"):
        InferenceMeasurement(
            example_id="example-1",
            dataset="biography",
            arm_id=BASELINE_PREFILL_ARM,
            prompt_tokens=bad_tokens,
            completion_tokens=1,
            ttft_seconds=0.0,
            time_to_completion_seconds=0.0,
            output_text="",
        )

    with pytest.raises(ValueError, match="completion_tokens must be a non-negative integer"):
        InferenceMeasurement(
            example_id="example-1",
            dataset="biography",
            arm_id=BASELINE_PREFILL_ARM,
            prompt_tokens=1,
            completion_tokens=bad_tokens,
            ttft_seconds=0.0,
            time_to_completion_seconds=0.0,
            output_text="",
        )
