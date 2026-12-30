"""Recompute the paper comparison's statistics and decisions from its evidence record.

    python benchmarks/appendix/paper-parity/verify_paper_parity.py [--skip-bootstrap]

The record holds each example's F1 from Cachet and from the authors' code. This checks the
record's self-digest, that it holds the examples ``campaign-plan.json`` registers, every
difference, interval, and decision, and the one-factor tests of InfoFlow KV's gap. Parts of
the phase that have not run are absent from the record. Exits non-zero on any mismatch.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RECORD = HERE / "paper-parity.json"
PLAN_PATH = HERE / "campaign-plan.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
RECORD_TYPE = "cachet.paper_parity.v1"
FULL = "full_prefill"
RULE = PLAN["pass_rule"]
RESAMPLES, SEED = PLAN["bootstrap"]["resamples"], PLAN["bootstrap"]["seed"]
# Attuner is checked once per adapter, each against the same full prefill.
CHECKS = {"kv_packet": "kv_packet", "infoflow_kv": "infoflow_kv", "attuner_local": "attuner", "attuner_true": "attuner"}
GAP_ARMS = (FULL, "vanilla_prefill", "infoflow_kv")

# A check's dataset cell is {"ids": [...], "cachet": {arm: [F1]}, "authors": {arm: [F1]}}, in one order.
# KV Packet's also has "counts", {side: {arm: [[true positives, false positives, false negatives]]}}.
# A gap cell is {dataset: {"ids": [...], arm: [F1]}}, its ids in the same order in every cell.
# "gap_prompts_keeping_answers" is {dataset: [ids]}: the prompts whose cut documents still hold an accepted answer.
# "gap_metric" is {setup: {metric: {dataset: {arm: [F1]}}}}: the same answers under each setup's own metric.


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def closed_sha256(record: Mapping[str, Any]) -> str:
    return hashlib.sha256(canonical({**record, "closed_record_sha256": ""}).encode("utf-8")).hexdigest()


def _r(value: float) -> float:
    return round(value, 6)


def interval(values: list[float]) -> list[float]:
    values.sort()

    def percentile(fraction: float) -> float:
        position = fraction * (len(values) - 1)
        lower = int(position)
        return values[lower] + (values[min(lower + 1, len(values) - 1)] - values[lower]) * (position - lower)

    return [_r(percentile(0.025)), _r(percentile(0.975))]


def count_f1(counts: Sequence[int]) -> float:
    true, extra, missed = counts
    return 2 * true / (2 * true + extra + missed) if true else 0.0


def pooled_f1(counts: Sequence[Sequence[int]]) -> float:
    """Upstream's reported metric: F1 of the token counts summed over examples."""

    return count_f1([sum(column) for column in zip(*counts, strict=True)])


def mean_difference(groups: Mapping[str, Sequence[float]], label: str, *, resamples: int) -> dict[str, Any]:
    """The mean over every example, resampled within each dataset."""

    size = sum(len(values) for values in groups.values())
    out: dict[str, Any] = {"examples": size, "difference": _r(sum(map(sum, groups.values())) / size)}
    if resamples:
        rng = random.Random(f"{SEED}:{label}")
        out["ci95"] = interval([sum(sum(rng.choices(values, k=len(values))) for values in groups.values()) / size for _ in range(resamples)])
    return out


def within(result: Mapping[str, Any], margin: float) -> bool | None:
    return None if "ci95" not in result else -margin <= result["ci95"][0] and result["ci95"][1] <= margin


def check_statistics(name: str, check: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    """One method's comparison and decision. Without resamples the decision is None unless full prefill already fails it."""

    method, cells = CHECKS[name], check["datasets"]
    differences = {
        arm: {dataset: [ours - theirs for ours, theirs in zip(cell["cachet"][arm], cell["authors"][arm], strict=True)] for dataset, cell in cells.items()}
        for arm in (FULL, method)
    }
    out: dict[str, Any] = {"means": {
        dataset: {side: {arm: _r(statistics.fmean(scores)) for arm, scores in cell[side].items()} for side in ("cachet", "authors")} for dataset, cell in cells.items()
    }}
    for arm, by_dataset in differences.items():
        out[arm] = {
            "datasets": {dataset: mean_difference({dataset: values}, f"{name}:{arm}:{dataset}", resamples=resamples) for dataset, values in by_dataset.items()},
            "pooled": mean_difference(by_dataset, f"{name}:{arm}:pooled", resamples=resamples),
        }
    conditions: dict[str, bool | None] = {
        "full_prefill_agrees": all(abs(cell["difference"]) <= RULE["full_prefill_max_abs_mean_difference"] for cell in out[FULL]["datasets"].values()),
    }
    per_dataset = [within(cell, RULE["method_interval_within_per_dataset"]) for cell in out[method]["datasets"].values()]
    conditions["every_dataset_within_margin"] = None if None in per_dataset else all(per_dataset)
    conditions["pooled_within_margin"] = within(out[method]["pooled"], RULE["method_interval_within_pooled"])
    if method == "infoflow_kv":
        overlaps = check["token_overlap"]
        out["median_token_overlap"] = _r(statistics.median(value for values in overlaps.values() for value in values))
        conditions["same_tokens_chosen"] = out["median_token_overlap"] >= RULE["infoflow_kv_min_median_overlap"]
    if method == "kv_packet":
        out["pooled_f1"] = {
            dataset: {side: {arm: _r(pooled_f1(counts)) for arm, counts in arms.items()} for side, arms in cell["counts"].items()} for dataset, cell in cells.items()
        }
    out["conditions"] = conditions
    out["matches"] = False if False in conditions.values() else None if None in conditions.values() else True
    return out


def closed_share(full: float, plain: float, method: float) -> float:
    return (method - plain) / (full - plain)


def gap_statistics(gap: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    """Each cell's closed share over both datasets, and how far each factor moves it from the cell it changes."""

    cells = {name: {arm: [score for dataset in PLAN["gap"]["questions"] for score in cell[dataset][arm]] for arm in GAP_ARMS} for name, cell in gap.items()}
    sizes = [PLAN["gap"]["questions"][dataset] for dataset in PLAN["gap"]["questions"]]
    out: dict[str, Any] = {"closed_share": {name: _r(closed_share(*(statistics.fmean(cell[arm]) for arm in GAP_ARMS))) for name, cell in cells.items()}, "factors": {}}
    against = {name: cell["against"] for name, cell in PLAN["gap"]["cells"].items() if "against" in cell and name in cells}
    draws: dict[str, list[float]] = {name: [] for name in against}
    rng = random.Random(f"{SEED}:gap")
    for _ in range(resamples):
        offset, chosen = 0, []
        for size in sizes:
            chosen += [offset + index for index in rng.choices(range(size), k=size)]
            offset += size
        shares = {name: closed_share(*(sum(map(cell[arm].__getitem__, chosen)) for arm in GAP_ARMS)) for name, cell in cells.items()}
        for name, base in against.items():
            draws[name].append(shares[name] - shares[base])
    for name, base in against.items():
        change = out["closed_share"][name] - out["closed_share"][base]
        factor: dict[str, Any] = {"against": base, "change": _r(change)}
        if resamples:
            factor["ci95"] = interval(draws[name])
            factor["cause"] = abs(change) >= PLAN["gap"]["cause_if_closed_share_moves_by"] and not factor["ci95"][0] <= 0 <= factor["ci95"][1]
        out["factors"][name] = factor
    return out


def kept_answer_shares(gap: Mapping[str, Any], kept: Mapping[str, Sequence[str]]) -> dict[str, float]:
    """The closed share of the short-document cell and its base on the prompts that keep their answers."""

    shares = {}
    for name in ("authors_setup", "short_documents"):
        means = []
        for arm in GAP_ARMS:
            means.append(statistics.fmean([score for dataset in kept for i, score in zip(gap[name][dataset]["ids"], gap[name][dataset][arm], strict=True) if i in set(kept[dataset])]))
        shares[name] = _r(closed_share(*means))
    return {**shares, "change": _r(shares["short_documents"] - shares["authors_setup"])}


def document_comparison(gap: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    """Not registered: large pages against small documents at one wording, length, and token count."""

    pages, small = "prompt_on_authors_documents", "long_context"
    cells = {name: {arm: [score for dataset in PLAN["gap"]["questions"] for score in gap[name][dataset][arm]] for arm in GAP_ARMS} for name in (pages, small)}
    shares = {name: closed_share(*(statistics.fmean(cell[arm]) for arm in GAP_ARMS)) for name, cell in cells.items()}
    out: dict[str, Any] = {"registered": False, "change": _r(shares[small] - shares[pages])}
    rng, draws = random.Random(f"{SEED}:document-comparison"), []
    for _ in range(resamples):
        offset, chosen = 0, []
        for size in PLAN["gap"]["questions"].values():
            chosen += [offset + index for index in rng.choices(range(size), k=size)]
            offset += size
        drawn = {name: closed_share(*(sum(map(cell[arm].__getitem__, chosen)) for arm in GAP_ARMS)) for name, cell in cells.items()}
        draws.append(drawn[small] - drawn[pages])
    if resamples:
        out["ci95"] = interval(draws)
    return out


def derive(record: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    out: dict[str, Any] = {"checks": {name: check_statistics(name, check, resamples=resamples) for name, check in record["checks"].items()}}
    if "gap" in record:
        out["gap"] = gap_statistics(record["gap"], resamples=resamples)
    if "gap_prompts_keeping_answers" in record:
        out["gap_prompts_keeping_answers"] = kept_answer_shares(record["gap"], record["gap_prompts_keeping_answers"])
    if {"prompt_on_authors_documents", "long_context"} <= set(record.get("gap", {})):
        out["document_comparison"] = document_comparison(record["gap"], resamples=resamples)
    if "gap_metric" in record:
        out["gap_metric"] = {
            setup: {
                metric: _r(closed_share(*(statistics.fmean([score for dataset in PLAN["gap"]["questions"] for score in by_dataset[dataset][arm]]) for arm in GAP_ARMS)))
                for metric, by_dataset in metrics.items()
            }
            for setup, metrics in record["gap_metric"].items()
        }
    return out


def structure_issues(record: Mapping[str, Any]) -> list[str]:
    issues = []
    expected = {
        "kv_packet": {dataset: None for dataset in PLAN["kv_packet"]["datasets"]},
        "infoflow_kv": {dataset: PLAN["infoflow_kv"]["scored_examples"] for dataset in PLAN["infoflow_kv"]["datasets"]},
        "attuner": {PLAN["attuner"]["evaluation"]["dataset"]: PLAN["attuner"]["evaluation"]["examples"]},
    }
    for name, check in record["checks"].items():
        method = CHECKS[name]
        if list(check["datasets"]) != list(expected[method]):
            issues.append(f"{name}: datasets differ from the plan")
            continue
        for dataset, cell in check["datasets"].items():
            size = len(cell["ids"])
            wanted = [end for _, end in (PLAN["kv_packet"]["positions"], PLAN["kv_packet"]["extended_positions"])] if method == "kv_packet" else [expected[method][dataset]]
            if size not in wanted or len(set(cell["ids"])) != size:
                issues.append(f"{name}: {dataset} holds {size} examples, not the plan's")
            if any(arm not in cell[side] or len(scores) != size for side in ("cachet", "authors") for arm in (FULL, method) for scores in cell[side].values()):
                issues.append(f"{name}: {dataset} must score every example in both arms on both sides")
            if any(not 0 <= score <= 1 for side in ("cachet", "authors") for scores in cell[side].values() for score in scores):
                issues.append(f"{name}: {dataset} has a score outside 0 to 1")
            if method == "kv_packet" and any(
                [_r(count_f1(counts)) for counts in cell["counts"][side][arm]] != [_r(score) for score in cell[side][arm]] for side in ("cachet", "authors") for arm in (FULL, method)
            ):
                issues.append(f"{name}: {dataset} has a score that its token counts do not give")
        if method == "infoflow_kv" and {d: len(v) for d, v in check.get("token_overlap", {}).items()} != {d: PLAN["infoflow_kv"]["overlap_examples_per_dataset"] for d in expected[method]}:
            issues.append(f"{name}: token overlap must cover the plan's examples")
    if "gap" in record:
        gap, base = record["gap"], record["gap"].get("our_setup", {})
        if not {"authors_setup", "our_setup"} <= set(gap) <= set(PLAN["gap"]["cells"]):
            issues.append("gap: cells differ from the plan")
        elif any(list(cell[dataset]["ids"]) != list(base[dataset]["ids"]) or len(cell[dataset]["ids"]) != size or any(len(cell[dataset][arm]) != size for arm in GAP_ARMS)
                 for cell in gap.values() for dataset, size in PLAN["gap"]["questions"].items()):
            issues.append("gap: every cell must score the same questions in the same order")
    return issues


def without_bootstrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        skipped = ("ci95", "cause", "matches", "every_dataset_within_margin", "pooled_within_margin")
        return {key: without_bootstrap(item) for key, item in value.items() if key not in skipped}
    return value


def verify(record: Mapping[str, Any], *, bootstrap: bool = True) -> list[str]:
    issues = []
    if record.get("record_type") != RECORD_TYPE:
        issues.append(f"record_type must be {RECORD_TYPE}")
    if record.get("closed_record_sha256") != closed_sha256(record):
        issues.append("closed_record_sha256 does not match the record")
    if record.get("campaign_plan_sha256") != hashlib.sha256(PLAN_PATH.read_bytes()).hexdigest():
        issues.append("campaign_plan_sha256 does not match campaign-plan.json")
    issues += structure_issues(record)
    if issues:
        return issues
    derived, stored = derive(record, resamples=RESAMPLES if bootstrap else 0), record["derived"]
    if not bootstrap:
        derived, stored = without_bootstrap(derived), without_bootstrap(stored)
    return [f"{key} differs from the values derived from the rows" for key in sorted(stored.keys() | derived.keys()) if canonical(stored.get(key)) != canonical(derived.get(key))]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, default=RECORD)
    parser.add_argument("--skip-bootstrap", action="store_true")
    args = parser.parse_args(argv)
    record = json.loads(args.record.read_text(encoding="utf-8"))
    issues = verify(record, bootstrap=not args.skip_bootstrap)
    for issue in issues:
        print(f"FAIL: {issue}")
    if not issues:
        print(f"OK: {record['closed_record_sha256']}")
    return 1 if issues else 0


if __name__ == "__main__":
    sys.exit(main())
