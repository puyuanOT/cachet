"""Tests of the loader profile that Phase B's changes are chosen from."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "faster-loading"
PLAN = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def profile():
    return _module("loader_profile", EVIDENCE_DIR / "loader_profile.py")


@pytest.fixture
def small(profile, tmp_path, monkeypatch):
    """The probe with a tiny layout on the CPU, and BLAKE3 stubbed because it is not a test dependency."""

    torch = pytest.importorskip("torch")
    probe = _module("cold_load_probe", APPENDIX / "vllm-0300-l40s-cold-load-probe" / "cold_load_probe.py")
    monkeypatch.setattr(probe, "Layout", functools.partial(probe.Layout, total_tokens=640, num_layers=3, kv_heads=2, head_dim=8))
    monkeypatch.setattr(profile, "READERS", (2,))
    monkeypatch.setitem(sys.modules, "blake3", SimpleNamespace(blake3=hashlib.sha3_256))
    layout, half = probe.Layout(), probe.Layout(head_dim=4)
    payloads = {"bfloat16": probe.write_payloads(tmp_path / "bf16", layout, 3), "int8": probe.write_payloads(tmp_path / "int8", half, 3)}
    return SimpleNamespace(torch=torch, probe=probe, loader=probe.Loader(torch, torch.device("cpu"), layout), payloads=payloads)


def test_the_profile_times_every_variant_on_the_same_tokens(profile, small, monkeypatch):
    # The page cache cannot be controlled on every test host.
    monkeypatch.setattr(small.probe, "make_cold", lambda paths: None)
    monkeypatch.setattr(small.probe, "make_warm", lambda paths: None)
    loads = profile.profile_loads(small.probe, small.torch, small.loader, small.payloads, repeats=2, slot_bytes=1 << 16)
    assert len(loads) == 2 * 1 * 6 * 4
    bytes_of = {(job["dtype"], job["loads"]): job["bytes"] for job in loads}
    assert bytes_of["bfloat16", 1] == small.payloads["bfloat16"][0].sidecar.payload_bytes == 2 * bytes_of["int8", 1]
    assert bytes_of["bfloat16", 3] == 3 * bytes_of["bfloat16", 1]
    pinned = profile.profile_pinned(small.probe, small.torch, small.loader, small.payloads, repeats=1)
    assert [(run["dtype"], run["loads"], run["bytes"]) for run in pinned] == [(dtype, count, bytes_of[dtype, count]) for dtype in profile.DTYPES for count in (1, 3)]
    parts = profile.profile_parts(small.probe, small.torch, small.loader, small.payloads, repeats=1, hashed_bytes=4 << 20)
    summary = profile.summarize({"loads": loads, "pinned": pinned, "parts": parts})
    assert len(summary["load_job_s"]) == 24 and set(summary["injection_s"]) == set(profile.DTYPES)


def test_each_checksum_variant_still_rejects_other_bytes(profile, small):
    from vllm_kv_injection import cold_load

    io = cold_load.ColdLoadIO(device=small.loader.device, readers=2, slot_bytes=1 << 16)
    injections = profile.make_injections(small.probe, small.torch, small.loader, "bfloat16")
    payload = small.payloads["bfloat16"][0]
    other = profile.with_checksum(payload, "blake3")
    with profile.loader_checksum("blake3"):
        profile.run_job(small.torch, small.loader, io, [other], injections)
        with pytest.raises(RuntimeError, match="failed"):
            profile.run_job(small.torch, small.loader, io, [payload], injections)
    assert cold_load.hashlib is hashlib
    data = bytearray(payload.shadow.read_bytes())
    data[1234] ^= 1
    payload.shadow.write_bytes(data)
    for checksum, chosen in (("sha256", payload), ("blake3", other)):
        with profile.loader_checksum(checksum), pytest.raises(RuntimeError, match="failed"):
            profile.run_job(small.torch, small.loader, io, [chosen], injections)
    io.executor.shutdown(wait=True)


def test_int8_bytes_are_scaled_back_before_injection(profile, small, monkeypatch):
    torch, seen = small.torch, []
    monkeypatch.setattr(small.probe, "make_inject", lambda *_args: lambda layer, layer_bytes: seen.append((layer, layer_bytes)))
    inject = profile.make_injections(small.probe, torch, small.loader, "int8")[0]
    values = torch.arange(640 * 2 * 2 * 8, dtype=torch.int64).remainder(200).sub(100).to(torch.int8)
    inject(1, values.view(torch.uint8))
    (layer, decoded), = seen
    assert layer == 1 and torch.allclose(decoded.view(torch.bfloat16).float(), values.float() * 0.01, atol=0.01)


def test_the_generator_profile_runs_the_release_commands(profile, tmp_path):
    handoffs, sidecars = profile.generator_commands("python", tmp_path / "in.jsonl", tmp_path, tmp_path / "p.prof", generator_version="5.12.1")
    assert handoffs[1:5] == ["-m", "cProfile", "-o", str(tmp_path / "p.prof")] and "document_kv_cache.benchmark_handoff_bundles" in handoffs
    assert {"--segment-per-document", "--payload-chunk-checksums"} <= set(handoffs) and handoffs[handoffs.index("--output-manifest-json") + 1] == sidecars[sidecars.index("--manifest") + 1]
    assert handoffs[handoffs.index("--generator-version") + 1] == "5.12.1"
    import cProfile

    cProfile.runctx("sorted(range(1000))", {}, {}, str(tmp_path / "stats"))
    assert any("sorted" in row["function"] and row["calls"] == 1 for row in profile.functions(tmp_path / "stats"))


def test_development_examples_share_nothing_with_training_or_test_questions():
    development = _module("development_inputs", EVIDENCE_DIR / "development_inputs.py")
    rows = [{"example_id": f"e{index}", "query": f"Question {index}?", "documents": [{"chunks": ["a", {"text": "b"}]}]} for index in range(40)]
    rows[5]["query"] = "question  1"  # the same question as a training example
    chosen = development.choose(rows, {"e1", "e2"}, {"question 3"}, 36)
    assert {row["example_id"] for row in chosen} == {f"e{index}" for index in range(40)} - {"e1", "e2", "e3", "e5"}
    assert chosen == development.choose(rows, {"e1", "e2"}, {"question 3"}, 36) and all(row["metadata"] == {"split": "development"} for row in chosen)
    with pytest.raises(ValueError):
        development.choose(rows, {"e1", "e2"}, {"question 3"}, 37)
    assert list(development.paragraphs(rows[:1])) == ["ab"]
    rule = PLAN["int8_quality_rule"]
    assert development.EXAMPLES == {**rule["development_examples"], "niah": rule["new_niah_prompts"]} and set(rule["inputs_sha256"]) == {f"{name}.jsonl" for name in development.EXAMPLES}


def test_the_readme_states_the_plans_rules():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    rule, budget = PLAN["adoption_rule"], PLAN["budget"]
    assert (rule["min_ttft_ratio"], rule["max_slowdown"]) == (1.10, 0.03) and (budget["cap_gpu_hours"], budget["projection_stop_gpu_hours"]) == (45, 36)
    for phrase in (
        "at least 10% faster", "more than 3% slower", "drops by more than 0.02", "capped at 45 GPU-hours", "passes 36", "10,000 paired bootstrap resamples", "seed 20261224",
        "2,000 development examples", "300 newly built NIAH prompts", "at most six nodes at once",
    ):
        assert phrase in readme, phrase


def test_the_plan_pins_the_scale_table_before_int8_is_scored():
    rule, amended = PLAN["int8_quality_rule"], PLAN["amended_before_serving_runs"]
    assert len(bytes.fromhex(rule["scale_table_sha256"])) == 32 and amended["not_built"] == ["pinned_memory_cache"]
    assert not set(amended["scale_table"]["calibration_inputs_sha256"].values()) & set(rule["inputs_sha256"].values())


def test_the_plan_pins_the_inputs_it_reuses():
    final = json.loads((APPENDIX / "final-method-comparison" / "campaign-plan.json").read_text(encoding="utf-8"))
    published = {job["input_file"]: job["input_sha256"] for job in final["latency"]["jobs"]}
    assert PLAN["latency"]["inputs_sha256"] == {name: published[name] for name in PLAN["latency"]["inputs_sha256"]} and len(PLAN["latency"]["inputs_sha256"]) == 4
    assert PLAN["profile"]["probe_sha256"] == hashlib.sha256((APPENDIX / "vllm-0300-l40s-cold-load-probe" / "cold_load_probe.py").read_bytes()).hexdigest()


def test_the_record_holds_and_the_readme_quotes_it(verifier):
    record = json.loads(verifier.RECORD.read_text(encoding="utf-8"))
    assert verifier.verify(record, bootstrap=False) == []
    derived, readme = record["derived"], (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert derived["adopted"] == {"blake3_chunk_digests": True, "int8_payloads": True, "cold_read_check": False}
    loaders, host, quality = derived["loaders"]["median_ttft_s"], derived["host_memory"], derived["int8_quality"]["methods"]
    for residency, label in (("cold", "Local disk"), ("resident", "Host memory")):
        for level, times in loaders[residency].items():
            row = [times[name] for name in ("today", "blake3", "blake3_int8", "blake3_int8_fast_check", "full_prefill")]
            assert f"| {label} | {level} | " + " | ".join(f"{value:.2f}" for value in row) + " |" in readme
    methods = PLAN["latency"]["methods"]
    for level, times in host["median_ttft_s"].items():
        assert f"| {level} | " + " | ".join(f"{times[arm]:.2f}" for arm in ("full_prefill", *methods)) + " |" in readme
        cells = [host["full_prefill_over_method"][level][method] for method in methods]
        assert " | ".join(f"{cell['ratio']:.2f} [{cell['ci95'][0]:.2f}, {cell['ci95'][1]:.2f}]" for cell in cells) in readme
    for method, label in (("vanilla_prefill", "Vanilla KV"), ("kv_packet", "KV Packet"), ("attuner", "Attuner"), ("infoflow_kv", "InfoFlow KV")):
        scores = [f"{quality[method]['datasets'][name]['bfloat16']:.3f} / {quality[method]['datasets'][name]['int8_scaled']:.3f}" for name in ("hotpotqa", "musique")]
        difference = quality[method]["sets"]["development"]
        numbers = [f"{'+' if value >= 0 else '−'}{abs(value):.4f}" for value in (difference["difference"], *difference["ci95"])]
        assert f"| {label} | " + " | ".join(scores) + f" | {numbers[0]} [{numbers[1]}, {numbers[2]}] |" in readme


def test_the_profile_record_gives_the_times_the_readme_quotes(profile):
    record = json.loads((EVIDENCE_DIR / "loader-profile.json").read_text(encoding="utf-8"))
    assert record["script_sha256"] == hashlib.sha256((EVIDENCE_DIR / "loader_profile.py").read_bytes()).hexdigest()
    summary = profile.summarize(record)
    assert summary == record["summary"]
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    for dtype, label in (("bfloat16", "bf16"), ("int8", "int8")):
        for checksum, name in (("sha256", "SHA-256 (today)" if dtype == "bfloat16" else "SHA-256"), ("blake3", "BLAKE3")):
            times = [summary["load_job_s"][f"{dtype} {checksum} 8 {condition}"] for condition in ("1 cold", "3 cold", "1 warm", "3 warm")]
            assert f"| {label} | {name} | " + " | ".join(f"{value:.2f}" for value in times) + " |" in readme


@pytest.mark.parametrize("ahead", (True, False))
def test_each_example_is_served_from_both_dtypes_and_its_payloads_deleted(tmp_path, ahead):
    quality = _module("int8_quality", EVIDENCE_DIR / "int8_quality.py")
    asked = []

    class LLM:
        def generate(self, requests, transfer, use_tqdm):
            asked.append((requests[0]["prompt_token_ids"], transfer))
            text = "<final_answer>Ada</final_answer>" if transfer[1] == "bfloat16" else "no answer block"
            return [SimpleNamespace(outputs=[SimpleNamespace(text=text, token_ids=[1, 2, 3])])]

    def batches():
        for number in range(2):
            directory = tmp_path / f"batch-{number}"
            directory.mkdir()
            examples = [SimpleNamespace(example_id=f"e{number}{index}", dataset="hotpotqa", references=("Ada",), metadata={}) for index in range(2)]
            transfers = {(dtype, method, example.example_id): (method, dtype) for dtype in quality.DTYPES for method in ("vanilla_prefill", "infoflow_kv") for example in examples}
            yield quality.Batch(directory, examples, {example.example_id: [number] for example in examples}, transfers)

    rows = list(quality.serve(LLM(), batches(), methods=["vanilla_prefill", "infoflow_kv"], sampling=lambda transfer: transfer, ahead=ahead))
    assert len(rows) == 2 * 2 * 2 * 2 and [prompt for prompt, _ in asked] == [[0]] * 8 + [[1]] * 8
    assert {(row["dtype"], row["score"]) for row in rows} == {("bfloat16", 1.0), ("int8_scaled", 0.0)} and "text" not in rows[0]
    assert [row["dtype"] for row in rows[:8:2]] == ["bfloat16", "bfloat16", "int8_scaled", "int8_scaled"] and not list(tmp_path.iterdir())


def test_int8_requests_carry_the_whole_prompt(tmp_path, monkeypatch):
    quality = _module("int8_quality", EVIDENCE_DIR / "int8_quality.py")
    entry = SimpleNamespace(example_id="e0", kv_transfer_params=lambda: {"document_kv.prompt_text_mode": "runtime", "document_kv.handoff_json": "h.json"})
    monkeypatch.setattr(quality, "layouts", lambda table: {dtype: dtype for dtype in quality.DTYPES})
    monkeypatch.setattr(quality, "write_handoffs", lambda generator, path, dataset, methods, layout, directory, adapter: {method: SimpleNamespace(entries=[entry]) for method in methods})
    generator = SimpleNamespace(tokenizer=lambda text, add_special_tokens: {"input_ids": [len(text)]})
    line = json.dumps({"example_id": "e0", "dataset": "hotpotqa", "query": "Who?", "expected_answer": "Ada", "documents": [{"document_id": "d", "title": "D", "text": "Ada."}]})
    (batch,) = quality.prepared(generator, [line], dataset="hotpotqa", methods=["vanilla_prefill"], table=tmp_path / "t", work=tmp_path / "work", batch=4)
    # Cachet's vLLM provider refuses a request whose prompt leaves out the cached prefix.
    assert batch.transfers == {(dtype, "vanilla_prefill", "e0"): {"document_kv.prompt_text_mode": "logical", "document_kv.handoff_json": "h.json"} for dtype in quality.DTYPES}


def test_the_int8_job_runs_each_run_once_and_stops_after_a_failure(tmp_path, monkeypatch):
    job = _module("int8_job", EVIDENCE_DIR / "int8_job.py")
    commands = []

    class Node:
        def __init__(self, wheel, local, label):
            self.python, self.local, self.log, self.versions, self.gpu = "python", local, local / "job.log", {}, "test"
            self.log.write_text("log")

        def run(self, command, item):
            commands.append(command)
            if item.get("name") == "bad":
                raise RuntimeError("no memory")
            if "--output" in command:
                Path(command[command.index("--output") + 1]).write_bytes(b"rows")

    monkeypatch.setattr(job, "Node", Node)
    monkeypatch.setattr(job.subprocess, "check_output", lambda *_args, **_options: "5.12.1\n")
    files = {}
    for name in ("cachet.whl", "int8_quality.py", "table.f32", "in.jsonl"):
        (tmp_path / name).write_text(name)
        files[name] = f"{tmp_path / name}={hashlib.sha256(name.encode()).hexdigest()}"
    volume = tmp_path / "volume"

    def main(label, *arguments):
        return job.main(["--run-label", label, "--output-dir", str(volume / label), "--wheel", files["cachet.whl"], "--local-root", str(tmp_path / "node"), *arguments])

    monkeypatch.setattr(job, "calibrate", lambda node, items, out: (out / "table.f32").write_text(items[0]["dataset"]))
    assert main("table", "--calibrate", json.dumps({"dataset": "hotpotqa"})) == 0 and (volume / "table" / "table.f32").read_text() == "hotpotqa"
    quality = ("--script", files["int8_quality.py"], "--table", files["table.f32"])
    runs = {name: ("--run", json.dumps({"name": name, "dataset": "hotpotqa", "input": files["in.jsonl"], "methods": "kv_packet", "end": 5, "options": ["--batch", "4"]})) for name in ("a", "bad", "later")}
    assert main("q", *quality, *runs["a"]) == 0
    assert (volume / "q" / "a" / "rows.jsonl").read_bytes() == b"rows" and commands[-1][-4:] == ["--batch", "4", "--end", "5"] and "--served-revision" in commands[-1]
    with pytest.raises(RuntimeError, match="no memory"):
        main("q", *quality, *runs["a"], *runs["bad"], *runs["later"])
    assert len(commands) == 2 and not (volume / "q" / "later").exists()
    with pytest.raises(SystemExit, match="q not started: q failed: RuntimeError: no memory"):
        main("q", *quality, *runs["later"])
    with pytest.raises(SystemExit):
        main("both", *quality, *runs["a"], "--calibrate", "{}")


def test_loader_passes_run_in_order_from_a_pinned_file_and_stop_at_a_failure(tmp_path):
    launcher = _module("loader_passes", EVIDENCE_DIR / "loader_passes.py")
    runner, log = tmp_path / "runner.py", tmp_path / "log"
    runner.write_text(
        "import sys, pathlib\nname = sys.argv[sys.argv.index('--benchmark-id') + 1]\nroot = pathlib.Path(sys.argv[sys.argv.index('--local-root') + 1])\n"
        f"(root / f'cachet-vllm-smoke-{{name}}').mkdir()\nopen({str(log)!r}, 'a').write(name + ' ')\nsys.exit(3 if name == 'bad' else 0)\n"
    )
    same_node = APPENDIX / "vllm-0300-l40s-resident-payloads" / "same_node_runner.py"

    def run(*names):
        passes = tmp_path / "passes.json"
        passes.write_text(json.dumps([["--benchmark-id", name, "--local-root", str(tmp_path)] for name in names]))
        pin = lambda path: f"{path}={hashlib.sha256(path.read_bytes()).hexdigest()}"  # noqa: E731
        return launcher.main(["--same-node-runner", pin(same_node), "--runner", str(runner), "--passes", pin(passes), "--stop-file", str(tmp_path / "STOP")])

    assert run("a", "b") == 0 and log.read_text() == "a b " and not list(tmp_path.glob("cachet-vllm-smoke-*"))
    with pytest.raises(subprocess.CalledProcessError):
        run("c", "bad", "never")
    assert log.read_text() == "a b c bad " and (tmp_path / "STOP").exists()
    with pytest.raises(SystemExit, match="not started"):
        run("d")


@pytest.fixture(scope="module")
def verifier():
    return _module("verify_faster_loading", EVIDENCE_DIR / "verify_faster_loading.py")


def _timings(seconds: float) -> dict:
    return {f"e{index}": [[seconds * (1 + index / 1000), 5.0], [seconds * (1 + index / 500), 5.0]] for index in range(32)}


def _loaders(verifier, **slower) -> dict:
    """Every variant 20% faster than the one before it, unless ``slower`` scales one variant's times."""

    order, jobs = ("today", *(variant for _, variant in verifier.CHANGES)), {}
    for job in ("hotpotqa", "musique"):
        jobs[job] = {
            variant: {residency: {level: {"full_prefill": _timings(1.0), "cache": _timings(0.8**step * slower.get(f"{variant}_{residency}_{level}", 1.0))} for level in verifier.LEVELS} for residency in verifier.RESIDENCIES}
            for step, variant in enumerate(order)
        }
    return jobs


def test_a_change_is_adopted_only_if_it_is_fast_enough_and_slows_no_cell(verifier):
    adopted = verifier.derive({"loaders": _loaders(verifier)}, resamples=100)["adopted"]
    assert adopted == {"blake3_chunk_digests": True, "int8_payloads": None, "cold_read_check": True}
    one_slow_cell = verifier.derive({"loaders": _loaders(verifier, blake3_cold_2=1.35)}, resamples=100)["adopted"]
    assert one_slow_cell["blake3_chunk_digests"] is False
    # Faster only at concurrency 2, or by less than 10%, is not enough.
    small = {f"blake3_{residency}_{level}": 1.25 * (0.8 if level == "2" else 0.95) for residency in verifier.RESIDENCIES for level in verifier.LEVELS}
    assert verifier.derive({"loaders": _loaders(verifier, **small)}, resamples=100)["adopted"]["blake3_chunk_digests"] is False


def _quality(losses: dict[tuple[str, str], int]) -> dict:
    sizes, methods = {"hotpotqa": 1000, "musique": 1000, "niah": 300}, PLAN["int8_quality_rule"]["methods"]
    out: dict = {}
    for method in methods:
        for name, size in sizes.items():
            if name == "niah" and method not in PLAN["amended_before_serving_runs"]["niah_quality_methods"]:
                continue
            old = [1.0] * size
            new = [0.0] * losses.get((method, name), 0) + [1.0] * (size - losses.get((method, name), 0))
            out.setdefault(method, {})[name] = {"ids": [f"{name}-{index}" for index in range(size)], "bfloat16": old, "int8_scaled": new, "same_answers": size}
    return out


def test_int8_needs_every_methods_quality_on_both_sets(verifier):
    keeps = lambda losses: verifier.quality_statistics(_quality(losses), resamples=400)["keeps_quality"]  # noqa: E731
    assert keeps({}) is True
    # 1.2% of the 2,000 development examples stays inside the margin, 2% does not, wherever they fall.
    assert keeps({("attuner", "hotpotqa"): 24}) is True and keeps({("attuner", "hotpotqa"): 40}) is False
    assert keeps({("kv_packet", "niah"): 1}) is True and keeps({("kv_packet", "niah"): 6}) is False


def test_the_verifier_checks_the_whole_loader_record(verifier, monkeypatch):
    monkeypatch.setattr(verifier, "RESAMPLES", 100)
    methods = PLAN["latency"]["methods"]
    host = {job.removesuffix("-16384.jsonl"): {level: {arm: _timings(1.0 if arm == "full_prefill" else 0.4) for arm in ("full_prefill", *methods)} for level in verifier.LEVELS} for job in PLAN["latency"]["inputs_sha256"]}
    record = {
        "record_type": verifier.RECORD_TYPE, "campaign_plan_sha256": hashlib.sha256((EVIDENCE_DIR / "campaign-plan.json").read_bytes()).hexdigest(),
        "loaders": _loaders(verifier), "host_memory": host, "int8_quality": _quality({}),
    }

    def close():
        record["closed_record_sha256"] = verifier.closed_sha256(record)

    record["derived"] = verifier.derive(record, resamples=100)
    close()
    assert verifier.verify(record) == [] and verifier.verify(record, bootstrap=False) == []
    assert record["derived"]["adopted"]["int8_payloads"] is True and record["derived"]["host_memory"]["full_prefill_over_method"]["4"]["attuner"]["ratio"] == 2.5
    record["derived"]["adopted"]["int8_payloads"] = False
    close()
    assert verifier.verify(record) == ["adopted differs from the values derived from the rows"]
    record["int8_quality"]["kv_packet"].pop("niah")
    record["loaders"]["hotpotqa"]["today"]["cold"]["1"]["cache"].popitem()
    close()
    assert verifier.verify(record) == ["loaders: hotpotqa must time every variant, residency, and level on the same examples", "int8_quality: kv_packet must cover hotpotqa, musique, niah"]
