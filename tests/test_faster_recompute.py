"""Tests of the recomputation profile that Phase C's changes are chosen from."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from test_selective_recompute import HEAD_DIM, KV_HEADS, LAYERS, SCORING, TinyDecoder  # noqa: E402

from vllm_kv_injection import selective_recompute as sr  # noqa: E402

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "faster-recompute"
PLAN = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def profile():
    spec = importlib.util.spec_from_file_location("recompute_profile", EVIDENCE_DIR / "recompute_profile.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def pack(bits):
    """``flashinfer.quantization.packbits`` with little-endian bit order."""

    flat = bits.flatten().bool()
    padded = torch.nn.functional.pad(flat, (0, -len(flat) % 8)).view(-1, 8).to(torch.uint8)
    return (padded << torch.arange(8, dtype=torch.uint8)).sum(dim=1, dtype=torch.uint8)


def kernel(query, key, value, *, custom_mask=None, packed_custom_mask=None, causal, kv_layout):
    """``flashinfer.single_prefill_with_kv_cache`` 0.6.18: ``[tokens, heads, head_dim]``, grouped KV heads, and a mask it packs itself unless it is given packed."""

    assert causal is False and kv_layout == "NHD"
    packed = pack(custom_mask) if packed_custom_mask is None else packed_custom_mask
    # The GPU kernel does not check this: it reads past the end of a shorter mask.
    assert packed.dtype == torch.uint8 and packed.shape == (-(-len(query) * len(key) // 8),)
    bits = (packed[:, None] >> torch.arange(8, dtype=torch.uint8)) & 1
    mask = bits.flatten()[: len(query) * len(key)].view(len(query), len(key)).bool()
    groups = query.shape[1] // key.shape[1]
    keys, values = (part.transpose(0, 1).repeat_interleave(groups, dim=0) for part in (key, value))
    return torch.nn.functional.scaled_dot_product_attention(query.transpose(0, 1), keys, values, attn_mask=mask).transpose(0, 1)


CONTEXT = {"segments": [[index % 60 for index in range(start, start + size)] for start, size in ((0, 9), (9, 40), (49, 35))], "question": [3, 1, 4, 1, 5]}


def _pages(blocks: int):
    generator = torch.Generator().manual_seed(3)
    return [torch.randn((blocks, KV_HEADS, 16, 2 * HEAD_DIM), generator=generator, dtype=torch.float64) for _ in range(LAYERS)]


@pytest.mark.parametrize("blocks", ((1, 2, 3, 4, 5), (4, 1, 6, 2, 0)))
def test_every_lead_chooses_the_same_tokens_and_writes_the_same_kv(profile, blocks):
    slots = torch.tensor([block * 16 + offset for block in blocks for offset in range(16)])
    results = {}
    for lead, parts in (profile.LEADS | profile.SECOND).items():
        pages = _pages(8)
        with profile.applied(parts, kernel):
            # The profile's own ratio would choose too few of 80 tokens to exercise both halves of the mask.
            profile.RATIO, ratio = 0.5, profile.RATIO
            try:
                chosen = profile.recompute(TinyDecoder(), pages, slots, CONTEXT, torch.device("cpu"), SCORING)
            finally:
                profile.RATIO = ratio
        results[lead] = (chosen.positions, pages)
    positions, pages = results["today"]
    assert len(positions) == 40 and int(positions[0]) >= 9 and not torch.equal(pages[-1], _pages(8)[-1])
    for lead, (other, written) in results.items():
        assert torch.equal(other, positions), lead
        assert all(torch.allclose(a, b, atol=1e-9) for a, b in zip(pages, written, strict=True)), lead
    assert sr.recompute_selection.__name__ == "recompute_selection" and sr._rotated.__name__ == "_rotated" and sr.ATTENTION_ROW_CHUNK == 1024
    assert sr.cached_attention.__name__ == "cached_attention" and sr.TritonCachedKV.read.__name__ == "read" and "slice_read" not in sr.TritonCachedKV.read.__qualname__


def test_a_second_context_never_reuses_the_first_ones_mask(profile):
    attend, rows = profile.flashinfer_attention(kernel), torch.randn(3, 4, 8, dtype=torch.float64)
    keys, values = torch.randn(2, 20, 2, 8, dtype=torch.float64)
    for positions in (torch.tensor([2, 5, 9]), torch.tensor([4, 11, 19])):
        assert torch.allclose(attend(rows, keys, values, positions), sr.cached_attention(rows, keys, values, positions), atol=1e-12)


def test_the_profile_compares_each_lead_with_todays_code_first(profile, monkeypatch):
    options = {"device": torch.device("cpu"), "dtype": torch.float64, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "scoring_layers": SCORING}
    agrees = profile.agreement(TinyDecoder(), [CONTEXT], kernel=kernel, **options)
    assert set(agrees) == set(profile.LEADS) and all(cell["same_tokens"] == cell["tokens"] == 12 and cell["kv_relative_error"] < 1e-9 for cell in agrees.values())

    def ignores_its_mask(query, key, value, *, packed_custom_mask, causal, kv_layout):
        return kernel(query, key, value, packed_custom_mask=torch.full_like(packed_custom_mask, 255), causal=causal, kv_layout=kv_layout)

    wrong = profile.agreement(TinyDecoder(), [CONTEXT], kernel=ignores_its_mask, **options)
    assert wrong["flashinfer"]["kv_relative_error"] > 1e-3 and wrong["slice_read"]["kv_relative_error"] < 1e-9


def test_the_profile_times_the_whole_and_each_stage(profile):
    rows = profile.measure_ours(
        TinyDecoder(), [CONTEXT], device=torch.device("cpu"), dtype=torch.float64, kv_heads=KV_HEADS, head_dim=HEAD_DIM, kernel=kernel, synchronize=lambda: None, repeats=2, scoring_layers=SCORING,
    )
    assert len(rows) == 2 * len(profile.LEADS) * 2 and {row["context_tokens"] for row in rows} == {80} and {row["recomputed_tokens"] for row in rows} == {12}
    staged = next(row["stages_s"] for row in rows if "stages_s" in row)
    assert set(staged) == {"embed", "project", "rotated", "read", "write", "cached_attention", "question_attention_norm", "select_highest", "finish"}
    summary = profile.summarize({"ours": {"rows": rows}, "authors": {"rows": [{"whole_s": 0.3}, {"whole_s": 0.5}, {"whole_s": 0.4}]}})
    assert summary["authors_whole_s"] == 0.4 and set(summary["ours_whole_s"]) == set(profile.LEADS)


def test_the_second_profiles_scoring_never_uses_another_attention(profile):
    """A kernel that returns other numbers changes what is recomputed, but never which tokens are chosen."""

    def other(query, key, value, *, packed_custom_mask, causal, kv_layout):
        return 2 * kernel(query, key, value, packed_custom_mask=packed_custom_mask, causal=causal, kv_layout=kv_layout)

    options = {"device": torch.device("cpu"), "dtype": torch.float64, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "scoring_layers": SCORING, "leads": profile.SECOND}
    agrees = profile.agreement(TinyDecoder(), [CONTEXT], kernel=other, **options)
    assert set(agrees) == set(profile.SECOND) and all(cell["same_tokens"] == cell["tokens"] == 12 for cell in agrees.values())
    for lead, cell in agrees.items():
        assert (cell["kv_relative_error"] > 1e-3) is lead.startswith("flashinfer"), lead


def test_chunks_split_the_rows_and_the_rotary_factors_are_computed_once(profile, monkeypatch):
    from document_kv_cache import rope

    sizes, factors, real = [], [], rope.rope_cos_sin
    monkeypatch.setattr(rope, "rope_cos_sin", lambda positions, **options: factors.append(len(positions)) or real(positions, **options))

    def counting(query, *args, **options):
        sizes.append(len(query))
        return kernel(query, *args, **options)

    options = {"device": torch.device("cpu"), "dtype": torch.float64, "kv_heads": KV_HEADS, "head_dim": HEAD_DIM, "scoring_layers": SCORING}
    profile.agreement(TinyDecoder(), [CONTEXT], kernel=counting, leads={"today": (), "all": profile.SECOND["flashinfer_4_all"]}, **options)
    # Twelve tokens in four chunks at every layer but the last; the question's five rows once, then the twelve once.
    assert sizes == [3] * 4 * (LAYERS - 1) and factors == [5, 12]


def test_the_readme_quotes_the_profile(profile):
    record = json.loads((EVIDENCE_DIR / "recompute-profile.json").read_text(encoding="utf-8"))
    assert record["inputs_sha256"] == PLAN["profile"]["contexts_sha256"] and record["repeats"] == PLAN["profile"]["repeats"]
    assert profile.summarize(record) == record["summary"]
    readme, summary = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8"), record["summary"]
    today = summary["ours_whole_s"]["today"]
    assert f"| Cachet today | {today:.3f} |" in readme
    for label, seconds in (("FlashInfer's attention", summary["ours_whole_s"]["flashinfer"]), ("Both", summary["ours_whole_s"]["both"]), ("The authors' code", summary["authors_whole_s"])):
        assert f"| {label} | {seconds:.3f} | {1 - seconds / today:.0%} less |" in readme


def test_the_readme_states_the_plans_rules():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    rule, budget = PLAN["acceptance_rule"], PLAN["budget"]
    assert (rule["target_s_at_16k"], rule["min_same_answers"], rule["answers"], rule["stop_if_profile_gain_below"]) == (0.30, 36, 40, 0.20)
    assert (budget["cap_gpu_hours"], budget["projection_stop_gpu_hours"]) == (20, 16)
    for phrase in ("0.30 s or less", "at least 36 of 40", "less than 20%", "exactly the same tokens", "0.25", "capped at 20 GPU-hours", "passes 16", "at most six nodes at once"):
        assert phrase in readme, phrase


def test_the_second_profile_misses_its_target_as_the_readme_says(profile):
    record = json.loads((EVIDENCE_DIR / "recompute-profile-second.json").read_text(encoding="utf-8"))
    assert record["variants"] == "second" and record["inputs_sha256"] == PLAN["profile"]["contexts_sha256"] and profile.summarize(record) == record["summary"]
    whole, second = record["summary"]["ours_whole_s"], PLAN["second_profile"]
    best = min(second["judged"], key=whole.__getitem__)
    assert best == "flashinfer_8_all" and whole[best] > second["target_s"]
    assert all(cell["same_tokens"] == cell["tokens"] for cell in record["ours"]["agreement"].values())
    readme, today = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8"), whole["today"]
    assert f"| Cachet today | {today:.3f} |" in readme and f"| The authors' code | {record['summary']['authors_whole_s']:.3f} |" in readme
    for name, seconds in whole.items():
        change = seconds / today - 1
        assert name == "today" or f"{seconds:.3f}" in readme and f"{abs(change):.0%} {'more' if change > 0 else 'less'}" in readme, name


def test_the_second_profile_is_registered_as_it_runs(profile):
    second = PLAN["second_profile"]
    assert second["variants"] == {name: list(parts) for name, parts in profile.SECOND.items()}
    assert second["judged"] == [name for name in profile.SECOND if name.endswith("_all")] and second["target_s"] == PLAN["acceptance_rule"]["target_s_at_16k"]
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    assert "if the fastest of these four has a median of 0.30 s or less" in readme


def test_the_plan_pins_what_it_reuses():
    canary = json.loads((APPENDIX / "infoflow-kv-vllm-canary" / "campaign-plan.json").read_text(encoding="utf-8"))
    assert PLAN["acceptance_rule"]["kv_max_error_over_change"] == canary["decision"]["kv_max_error_over_change"]
    for name, digest in PLAN["reused_sha256"].items():
        assert hashlib.sha256((APPENDIX / name).read_bytes()).hexdigest() == digest, name
