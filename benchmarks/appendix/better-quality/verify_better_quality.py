"""Recompute the better-quality phase's statistics and decisions from its evidence record.

    python benchmarks/appendix/better-quality/verify_better_quality.py [--skip-bootstrap]

The record holds every development example's exact match and F1 for every version, and every timed
request of the ratio curve. This checks the record's self-digest and that it holds what
``campaign-plan.json`` registers, and recomputes every mean, interval, and decision. Parts that have
not run are absent, and the decisions that need them are null. Exits non-zero on any mismatch.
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
RECORD = HERE / "better-quality.json"
PLAN_PATH = HERE / "campaign-plan.json"
PLAN = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
RECORD_TYPE = "cachet.better_quality.v1"
RESAMPLES, SEED = PLAN["bootstrap"]["resamples"], PLAN["bootstrap"]["seed"]
FULL, VANILLA, PUBLISHED = "full_prefill", "vanilla_prefill", "infoflow_kv"
RATIOS = PLAN["infoflow_ratios"]["methods"]
HIGHER = tuple(arm for arm in RATIOS if arm != PUBLISHED)
FASTER = PLAN["infoflow_ratios"]["faster_rule"]
DATASETS = PLAN["development"]["examples"]
AUTHORS, RETRAINED = "kv_packet_authors", "kv_packet_retrained"
ADAPTED = ("attuner_true_4k", "attuner_local_4k", "attuner_true_16k", "attuner_local_16k", AUTHORS, RETRAINED)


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


def difference(new: Mapping[str, Any], old: Mapping[str, Any], label: str, *, resamples: int) -> dict[str, Any]:
    """Mean F1 of ``new`` minus ``old``, paired by example, over both datasets; examples are resampled within each."""

    groups = {name: [a - b for a, b in zip(new[name]["f1"], old[name]["f1"], strict=True)] for name in DATASETS}
    size = sum(map(len, groups.values()))
    out: dict[str, Any] = {"f1_difference": _r(sum(map(sum, groups.values())) / size), "datasets": {name: _r(statistics.fmean(values)) for name, values in groups.items()}}
    if resamples:
        rng = random.Random(f"{SEED}:{label}")
        out["ci95"] = interval([sum(sum(rng.choices(values, k=len(values))) for values in groups.values()) / size for _ in range(resamples)])
        out["beats"] = out["ci95"][0] > 0
    return out


def comparisons(arms: Mapping[str, Any]) -> list[tuple[str, str]]:
    """Every pair the README names, new version first, of those that have run."""

    pairs = [(arm, reference) for arm in RATIOS for reference in (VANILLA, FULL)] + [(arm, PUBLISHED) for arm in HIGHER]
    pairs += [("attuner_local_4k", "attuner_true_4k"), ("attuner_true_16k", "attuner_true_4k"), ("attuner_local_16k", "attuner_local_4k"), (RETRAINED, AUTHORS)]
    return [pair for pair in pairs if pair[0] in arms and pair[1] in arms]


def quality_statistics(arms: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    means = {
        arm: {metric: {**{name: _r(statistics.fmean(cells[name][metric])) for name in DATASETS}, "all": _r(statistics.fmean([value for name in DATASETS for value in cells[name][metric]]))} for metric in ("f1", "exact_match")}
        for arm, cells in arms.items()
    }
    return {"means": means, "differences": {f"{new} - {old}": difference(arms[new], arms[old], f"{new}:{old}", resamples=resamples) for new, old in comparisons(arms)}}


def median_ttft(cells: Sequence[Mapping[str, Any]]) -> float:
    return statistics.median(repeat[0] for cell in cells for repeats in cell.values() for repeat in repeats)


def ttft_ratio(jobs: Sequence[Mapping[str, Any]], arm: str, label: str, *, resamples: int) -> dict[str, Any]:
    """Full prefill's median TTFT over the arm's, above 1 where the arm is faster; examples are resampled within each input."""

    out: dict[str, Any] = {"ratio": _r(median_ttft([job[FULL] for job in jobs]) / median_ttft([job[arm] for job in jobs]))}
    if resamples:
        rng, draws = random.Random(f"{SEED}:{label}"), []
        for _ in range(resamples):
            full: list[float] = []
            method: list[float] = []
            for job in jobs:
                for example in rng.choices(sorted(job[FULL]), k=len(job[FULL])):
                    full += [repeat[0] for repeat in job[FULL][example]]
                    method += [repeat[0] for repeat in job[arm][example]]
            draws.append(statistics.median(full) / statistics.median(method))
        out["ci95"] = interval(draws)
        out["faster"] = out["ci95"][0] > FASTER["interval_above"]
    return out


def latency_statistics(latency: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tokens in sorted({int(name.rsplit("-", 1)[1]) for name in latency}):
        jobs = [latency[name] for name in sorted(latency) if name.endswith(f"-{tokens}")]
        out[str(tokens)] = {
            "median_ttft_s": {arm: _r(median_ttft([job[arm] for job in jobs])) for arm in (FULL, VANILLA, *RATIOS)},
            "full_prefill_over_method": {arm: ttft_ratio(jobs, arm, f"ttft:{tokens}:{arm}", resamples=resamples) for arm in (VANILLA, *RATIOS)},
        }
    return out


def decisions(derived: Mapping[str, Any]) -> dict[str, Any]:
    """What goes to the final run by the plan's rules; null where a part has not run."""

    quality, latency = derived.get("quality"), derived.get("latency")
    out: dict[str, Any] = {"infoflow_ratios": None, "attuner_positions": None, "attuner_examples_per_dataset": None, "kv_packet_adapters": None}
    if quality is None:
        return out
    means, beats = quality["means"], {pair: cell["beats"] for pair, cell in quality["differences"].items()}
    if latency is not None and set(RATIOS) <= set(means):
        faster = [arm for arm in HIGHER if latency[str(FASTER["context_tokens"])]["full_prefill_over_method"][arm]["faster"]]
        # Equal F1 goes to the lower ratio, which costs less.
        out["infoflow_ratios"] = [PUBLISHED, *([max(faster, key=lambda arm: (means[arm]["f1"]["all"], -RATIOS[arm]))] if faster else [])]
    positions = beats.get("attuner_local_4k - attuner_true_4k")
    if positions is not None:
        out["attuner_positions"] = carried = "local" if positions else "true"
        more = beats.get(f"attuner_{carried}_16k - attuner_{carried}_4k")
        out["attuner_examples_per_dataset"] = None if more is None else 16000 if more else 4000
    retrained = beats.get(f"{RETRAINED} - {AUTHORS}")
    out["kv_packet_adapters"] = None if retrained is None else "retrained" if retrained else "authors"
    return out


def derive(record: Mapping[str, Any], *, resamples: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "quality" in record:
        out["quality"] = quality_statistics(record["quality"], resamples=resamples)
    if "latency" in record:
        out["latency"] = latency_statistics(record["latency"], resamples=resamples)
    if resamples:
        out["carried_forward"] = decisions(out)
    return out


def structure_issues(record: Mapping[str, Any]) -> list[str]:
    issues = []
    quality, adapters = record.get("quality", {}), record.get("adapter_sha256", {})
    known = {FULL, VANILLA, *RATIOS, *ADAPTED}
    if not set(quality) <= known:
        issues.append(f"quality: unknown versions {sorted(set(quality) - known)}")
    ids = {name: next((cells[name]["ids"] for cells in quality.values() if name in cells), []) for name in DATASETS}
    for arm, cells in quality.items():
        for name, size in DATASETS.items():
            cell = cells.get(name)
            if cell is None or not len(cell["ids"]) == len(set(cell["ids"])) == len(cell["f1"]) == len(cell["exact_match"]) == size or cell["ids"] != ids[name]:
                issues.append(f"quality: {arm} must score the same {size} {name} examples as every other version, in one order")
            elif not all(0 <= value <= 1 for metric in ("f1", "exact_match") for value in cell[metric]):
                issues.append(f"quality: {arm} has a {name} score outside 0 to 1")
    if set(adapters) != set(quality) & set(ADAPTED) or any(set(digests) != set(DATASETS) for digests in adapters.values()):
        issues.append("adapter_sha256 must name each trained version's adapter for both datasets")
    elif "attuner_true_4k" in adapters and adapters["attuner_true_4k"] != PLAN["attuner"]["current"]["adapter_sha256"]:
        issues.append("attuner_true_4k must be the current adapters")
    if len({canonical(digests) for digests in adapters.values()}) != len(adapters):
        issues.append("two versions share their adapters")
    if any(arm.endswith("_16k") for arm in quality):
        rule, teachers = PLAN["attuner"]["data"], record.get("new_teacher_answers", {})
        if set(teachers) != set(DATASETS) or any(cell["examples"] != rule["added_per_dataset"] or cell["capped"] > rule["max_capped_fraction"] * cell["examples"] for cell in teachers.values()):
            issues.append("new_teacher_answers must cover both datasets and stay under the capped limit")
    if "latency" in record:
        wanted = {name.removesuffix(".jsonl") for name in PLAN["infoflow_ratios"]["latency_inputs_sha256"]}
        if set(record["latency"]) != wanted:
            issues.append("latency: inputs differ from the plan")
        for name, arms in record["latency"].items():
            examples = {tuple(sorted(cell)) for cell in arms.values()}
            if set(arms) != {FULL, VANILLA, *RATIOS} or len(examples) != 1 or not all(repeats and all(0 < ttft <= done for ttft, done in repeats) for cell in arms.values() for repeats in cell.values()):
                issues.append(f"latency: {name} must time every ratio, Vanilla KV, and full prefill on the same examples")
    return issues


def without_bootstrap(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: without_bootstrap(item) for key, item in value.items() if key not in ("ci95", "beats", "faster", "carried_forward")}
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--skip-bootstrap", action="store_true", help="check everything but the intervals and the decisions that need them")
    args = parser.parse_args(argv)
    record = json.loads(RECORD.read_text(encoding="utf-8"))
    issues = verify(record, bootstrap=not args.skip_bootstrap)
    for issue in issues:
        print(f"FAIL: {issue}", file=sys.stderr)
    if not issues:
        print(f"OK: {record['closed_record_sha256']}")
    return 1 if issues else 0


if __name__ == "__main__":
    raise SystemExit(main())
