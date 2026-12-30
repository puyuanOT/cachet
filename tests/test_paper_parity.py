"""Tests of the paper comparison's plan and Attuner's retraining driver."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_kv_cache.attuner import READER_ADAPTER_SIDECAR

APPENDIX = Path(__file__).resolve().parents[1] / "benchmarks" / "appendix"
EVIDENCE_DIR = APPENDIX / "paper-parity"
BASE_DRIVER = APPENDIX / "attuner-upstream-reproduction" / "attuner_job.py"
PLAN = json.loads((EVIDENCE_DIR / "campaign-plan.json").read_text(encoding="utf-8"))


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def driver():
    spec = importlib.util.spec_from_file_location("attuner_retrain_job", EVIDENCE_DIR / "attuner_retrain_job.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_plan_pins_its_references_and_phase_1as_sources():
    attuner, earlier = PLAN["attuner"], json.loads((APPENDIX / "attuner-upstream-reproduction" / "campaign-plan.json").read_text(encoding="utf-8"))
    assert attuner["base_driver_sha256"] == _sha(BASE_DRIVER)
    assert attuner["phase_1a_record_sha256"] == _sha(APPENDIX / attuner["phase_1a_record"])
    assert attuner["upstream_archive_sha256"] == earlier["upstream"]["archive_sha256"]
    assert attuner["patch_sha256"] == _sha(APPENDIX / "attuner-upstream-reproduction" / "pic_pos_attuner.patch")
    assert attuner["model"] == f"{earlier['model']['id']}@{earlier['model']['revision']}"
    for method in ("kv_packet", "infoflow_kv"):
        assert PLAN[method]["reference_record_sha256"] == _sha(APPENDIX / PLAN[method]["reference_record"])
    assert {"data/prepared/mixed12k/train.jsonl", "data/prepared/musique/test.jsonl"} <= attuner["prepared_data_sha256"].keys()


def test_the_readme_states_the_plans_rules():
    readme = " ".join((EVIDENCE_DIR / "README.md").read_text(encoding="utf-8").split())
    rule = PLAN["pass_rule"]
    assert (rule["full_prefill_max_abs_mean_difference"], rule["method_interval_within_per_dataset"], rule["method_interval_within_pooled"]) == (0.03, 0.05, 0.03)
    for phrase in (
        "full prefill by more than 0.03 on a dataset", "lies within ±0.05 on every dataset and within ±0.03 over all of the method's datasets together",
        "Cachet also chooses is at least 0.9", "wider than ±0.025 on 500 examples", "within 3.0 of the paper's 58.06",
        "by at least 0.15 with a 95% interval that excludes 0", "10,000 paired bootstrap resamples of examples, with seed 20261223",
        "capped at 100 GPU-hours", "passes 80", "at most six at once", "read back with a matching SHA-256", "nothing is tuned on them",
    ):
        assert phrase in readme, phrase
    assert PLAN["budget"]["cap_gpu_hours"] == 100 and PLAN["budget"]["projection_stop_gpu_hours"] == 80


def test_the_gap_questions_are_quality_v2s_and_the_quoted_shares_recompute():
    upstream = json.loads((APPENDIX / PLAN["infoflow_kv"]["reference_record"]).read_text(encoding="utf-8"))["secondary"]["nosink"]
    for dataset, share in (("hotpotqa", 0.89), ("musique", 0.96)):
        scores = upstream[dataset]
        assert len(scores["ids"]) == PLAN["gap"]["questions"][dataset] == 199
        full, plain, method = (sum(scores[arm]) / 199 for arm in ("baseline", "no_recompute", "guided_recompute_norm"))
        assert (method - plain) / (full - plain) == pytest.approx(share, abs=0.006)


def test_shards_cover_each_source_once(driver):
    assert sum(driver.SOURCES.values()) == 12000
    for total in driver.SOURCES.values():
        assert sum(driver.shard_size(total, shard, 4) for shard in range(4)) == total
    assert [driver.shard_size(10, shard, 4) for shard in range(4)] == [3, 3, 2, 2]


def test_prepared_data_must_be_phase_1as(driver):
    expected = PLAN["attuner"]["prepared_data_sha256"]
    driver.check_prepared_data({**expected, "data/raw/other": "x"}, expected)
    with pytest.raises(SystemExit, match="musique/train.jsonl"):
        driver.check_prepared_data({**expected, "data/prepared/musique/train.jsonl": "0" * 64}, expected)


def test_keep_fails_when_the_volume_copy_differs(driver, tmp_path, monkeypatch):
    local = tmp_path / "adapter.pt"
    local.write_bytes(b"weights")
    assert driver.keep(local, tmp_path / "volume" / "adapter.pt") == {"path": "adapter.pt", "bytes": 7, "sha256": hashlib.sha256(b"weights").hexdigest()}
    monkeypatch.setattr(driver.shutil, "copyfile", lambda source, target: Path(target).write_bytes(b"weight"))
    with pytest.raises(SystemExit, match="does not match"):
        driver.keep(local, tmp_path / "volume" / "again.pt")


@pytest.fixture
def campaign(driver, tmp_path, monkeypatch):
    """The driver with the base driver's node work stubbed: upstream commands write what upstream would."""

    commands: list[list[str]] = []
    fail: set[str] = set()

    def load_base(path, expected_sha256):
        assert expected_sha256 == PLAN["attuner"]["base_driver_sha256"]
        spec = importlib.util.spec_from_file_location("attuner_job", path)
        base = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, base)
        spec.loader.exec_module(base)
        base.setup = lambda job: None
        base.prepare = lambda job: job.status.update(data_sha256=PLAN["attuner"]["prepared_data_sha256"])
        base.collect_scores = lambda job, label, copy, argv: (job.out / "scores" / f"{label}.json").write_text("{}")

        def sh(job, cmd, *, log, cwd=None, env=None):
            argv = cmd[1:]
            commands.append(argv)
            option = lambda name: argv[argv.index(name) + 1]  # noqa: E731
            if "--worker" in argv:
                if option("--datasets") in fail:
                    return 1
                name, shard, shards = option("--datasets"), int(option("--shard")), int(option("--shards"))
                part = Path(cwd) / driver.TEACHERS / name / "parts" / f"{shard}.jsonl"
                part.parent.mkdir(parents=True, exist_ok=True)
                done = len(part.read_text().splitlines()) if part.exists() else 0
                with part.open("a") as handle:
                    for index in range(done, driver.shard_size(driver.SOURCES[name], shard, shards)):
                        handle.write(json.dumps({"instance_id": f"{name}-{shard}-{index}"}) + "\n")
            elif "--collect" in argv:
                for name in driver.SOURCES:
                    parts = sorted((Path(cwd) / driver.TEACHERS / name / "parts").glob("*.jsonl"))
                    merged = Path(cwd) / driver.MERGED_TEACHERS / f"{name}.jsonl"
                    merged.parent.mkdir(parents=True, exist_ok=True)
                    merged.write_text("".join(part.read_text() for part in parts))
            elif "attuner.train" in argv:
                output = Path(cwd) / option("--output")
                (output / "adapter").mkdir(parents=True)
                for name in ("adapter/adapter.pt", "adapter/adapter_config.json", "summary.json", "run_manifest.json"):
                    (output / name).write_text(name)
            else:
                assert (Path(cwd) / option("--adapter") / "adapter.pt").exists()
                predictions = Path(cwd) / option("--output") / option("--methods") / "musique" / "predictions.jsonl"
                predictions.parent.mkdir(parents=True)
                predictions.write_text("{}\n")
            return 0

        base.Job.sh = sh
        return base

    monkeypatch.setattr(driver, "load_base", load_base)
    monkeypatch.setattr(driver, "SOURCES", {"musique": 10, "bigcodebench": 9, "personamem_v2": 8})

    def run(step: str, label: str, *, shard: int = 0, node: str = "") -> int:
        return driver.main([
            "--step", step, "--run-label", label, "--output-dir", str(tmp_path / "volume" / "runs" / label), "--keep-dir", str(tmp_path / "volume" / "kept"),
            "--plan", str(EVIDENCE_DIR / "campaign-plan.json"), "--base-driver", str(BASE_DRIVER), "--upstream-archive", "unused", "--patch", "unused",
            "--shard", str(shard), "--shards", "2", "--local-root", str(tmp_path / f"node-{node or label}"), "--mirror-interval-s", "3600",
        ])

    return SimpleNamespace(run=run, commands=commands, fail=fail, kept=tmp_path / "volume" / "kept", runs=tmp_path / "volume" / "runs")


def test_collection_resumes_on_a_new_node_and_training_keeps_every_output(driver, campaign):
    # A lost node left four of shard 0's five MuSiQue answers on the Volume.
    part = campaign.kept / "teachers" / "parts" / "musique" / "0.jsonl"
    part.parent.mkdir(parents=True)
    part.write_text("".join(json.dumps({"instance_id": f"earlier-{index}"}) + "\n" for index in range(4)))

    assert campaign.run("collect_shard", "teachers-0", shard=0) == 0
    assert campaign.run("collect_shard", "teachers-1", shard=1) == 0
    assert [json.loads(line)["instance_id"] for line in part.read_text().splitlines()] == [f"earlier-{index}" for index in range(4)] + ["musique-0-4"]
    manifest = json.loads((campaign.kept / "teachers" / "shard-0-of-2.json").read_text())
    assert manifest["files"]["musique"] == {"answers": 5, "bytes": part.stat().st_size, "path": "0.jsonl", "sha256": _sha(part)}

    for step, name, method in (("train_local", "local-positions", "pic_attuner"), ("train_true", "true-positions", "pic_pos_attuner")):
        assert campaign.run(step, name) == 0
        kept = campaign.kept / "adapters" / name
        files = json.loads((kept / "manifest.json").read_text())["files"]
        assert files["adapter/adapter.pt"]["sha256"] == _sha(kept / "adapter" / "adapter.pt")
        assert (kept / "musique-predictions.jsonl").exists()
        assert campaign.commands[-1][campaign.commands[-1].index("--methods") + 1] == method
        status = json.loads((campaign.runs / name / "status.json").read_text())
        assert status["phase"] == "complete" and set(status["steps"]) >= {"merge-teachers", f"eval-{name}"}
    assert {name: len((campaign.kept / "teachers" / "merged" / f"{name}.jsonl").read_text().splitlines()) for name in driver.SOURCES} == driver.SOURCES


def test_a_failed_job_keeps_its_retries_from_starting(campaign):
    campaign.fail.add("bigcodebench")
    with pytest.raises(SystemExit, match="collect-bigcodebench-0 failed with 1"):
        campaign.run("collect_shard", "teachers-0")
    # The answers finished before the failure are on the Volume.
    assert len((campaign.kept / "teachers" / "parts" / "musique" / "0.jsonl").read_text().splitlines()) == 5
    ran = len(campaign.commands)
    with pytest.raises(SystemExit, match="teachers-0 not started: teachers-0 failed: SystemExit: collect-bigcodebench-0 failed with 1"):
        campaign.run("collect_shard", "teachers-0", node="replacement")
    assert len(campaign.commands) == ran


def test_training_refuses_a_teacher_part_that_changed(campaign):
    for shard in (0, 1):
        campaign.run("collect_shard", f"teachers-{shard}", shard=shard)
    with (campaign.kept / "teachers" / "parts" / "personamem_v2" / "1.jsonl").open("a") as handle:
        handle.write("{}\n")
    with pytest.raises(SystemExit, match="differs from the SHA-256 its manifest records"):
        campaign.run("train_local", "local-positions")


def _module(name: str):
    spec = importlib.util.spec_from_file_location(name, EVIDENCE_DIR / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def inputs():
    return _module("paper_inputs")


@pytest.fixture(scope="module")
def serving():
    return _module("serve_paper_prompts")


@pytest.fixture(scope="module")
def parity_job():
    return _module("parity_job")


def _characters(text: str) -> list[int]:
    return [ord(character) for character in text]


def test_kv_packet_prompts_follow_upstreams_joins_and_wrap_each_document(inputs):
    entry = {"preamble": "P", "documents": ["ab", "c"], "task_prompt": "Q?", "answer": "A"}
    row = inputs.kv_packet_row(entry, _characters, 7)
    assert row["full"] == _characters("P ab c Q?")
    assert row["segments"] == [_characters("P"), [7] * 8 + _characters("ab") + [7] * 8, [7] * 8 + _characters("c") + [7] * 8]
    assert row["rest"] == _characters("Q?")
    assert inputs.kv_packet_row({**entry, "preamble": ""}, _characters, 7)["segments"][0][:9] == [7] * 8 + [ord("a")]
    assert row["source"]["example_sha256"] == hashlib.sha256('["P",["ab","c"],"Q?","A"]'.encode()).hexdigest()


def test_attuner_prompts_keep_every_token_and_put_gaps_with_the_next_document(inputs):
    # Documents are tokens 2-3 and 5-7; token 4 is a separator the authors compute fresh.
    row = inputs.attuner_row(list(range(10)), [(2, 4), (5, 8)])
    assert row["segments"] == [[0, 1, 2, 3], [4, 5, 6, 7]] and row["rest"] == [8, 9]
    assert [token for segment in row["segments"] for token in segment] + row["rest"] == row["full"]


def test_scores_follow_the_prompts_order_and_every_arm_answers_all_of_them():
    scorer = _module("score_paper_answers")
    prompts = [{"id": "b", "gold": "x"}, {"id": "a", "gold": "y"}]
    answers = [{"id": "a", "arm": "full_prefill", "text": "y"}, {"id": "b", "arm": "full_prefill", "text": "no"}, {"id": "a", "arm": "kv_packet", "text": "y"}]
    score = lambda prompt, text: {"f1": float(prompt["gold"] == text)}  # noqa: E731
    assert scorer.score_answers(prompts, answers, score, arms=["full_prefill"]) == {"full_prefill": {"ids": ["b", "a"], "f1": [0.0, 1.0]}}
    with pytest.raises(ValueError, match="different prompts"):
        scorer.score_answers(prompts, answers, score)
    with pytest.raises(ValueError, match="twice"):
        scorer.score_answers(prompts, [*answers, answers[0]], score)
    assert scorer.count_f1((2, 1, 1)) == pytest.approx(2 / 3) and scorer.count_f1((0, 4, 0)) == 0.0
    assert scorer.token_f1(["a", "b"], ["b", "c"]) == 0.5 and scorer.token_f1(["a"], []) == 0.0


@pytest.mark.parametrize("dataset", ("hotpotqa", "musique"))
def test_each_gap_cell_changes_one_thing(dataset):
    from document_kv_cache.benchmarks import BenchmarkExample
    from document_kv_cache.quality_v2 import quality_v2_scorer_registry
    from document_kv_cache.workflow import SourceDocument

    gap = _module("gap_inputs")

    def document(name: str, text: str) -> SourceDocument:
        return SourceDocument.from_texts(document_id=name, chunks={"text": text}, metadata={"title": name})

    examples = [
        BenchmarkExample(example_id=f"q{index}", dataset=dataset, query=f"Who is {index}?", references=(f"Person {index}",), documents=tuple(
            document(f"Title {index}-{place}", (f"Person {index} is here. " if place == 0 else "") + "word " * 60) for place in range(3)
        ))
        for index in range(12)
    ]
    template = _characters("\nTheir question")
    authors = [
        {"id": f"L{index}", "segments": [_characters("<s>"), _characters("a" * 400), _characters("b" * 90)], "rest": template, "question": [index],
         "full": _characters("<s>\n" + "a" * 400 + "\n" + "b" * 90 + "\n") + template, "source": {"input": f"who is {index}", "answers": [f"Alias {index}"]}}
        for index in (4, 7)
    ]
    gap.LONG_CONTEXT_TOKENS = 6000
    cells = gap.build_cells(authors, examples, _characters, lambda ids: "".join(map(chr, ids)), quality_v2_scorer_registry().get(dataset))
    assert set(cells) == {name for name, cell in PLAN["gap"]["cells"].items() if "against" in cell}
    assert all([row["id"] for row in rows] == ["L4", "L7"] and [row["our_id"] for row in rows] == ["q4", "q7"] for rows in cells.values())
    assert all(row["source"]["references"] == [f"Person {row['our_id'][1:]}", f"Alias {row['our_id'][1:]}"] for rows in cells.values() for row in rows)
    theirs, ours, short, long, more = (cells[name][0] for name in ("prompt_on_authors_documents", "prompt_on_our_documents", "short_documents", "long_context", "more_tokens_recomputed"))
    assert theirs["segments"] == authors[0]["segments"] and theirs["rest"] == more["rest"] == long["rest"] and theirs["full"][:-len(theirs["rest"])] == authors[0]["full"][:-len(template)]
    assert ours["segments"] == more["segments"] and ours["rest"] == short["rest"] == template
    assert [len(segment) for segment in short["segments"]] == [3, 250, 90] and "".join(map(chr, short["full"])) == "<s>\n" + "a" * 250 + "\n" + "b" * 90 + "\n\nTheir question"
    assert [row["max_tokens"] for row in (theirs, ours, short, long, more)] == [256, 32, 32, 256, 256]
    text = "".join(chr(token) for segment in long["segments"] for token in segment)
    assert 5000 < len(text) < 7500 and text.count("Person 4") == 1 and all(text.count(f'title="Title 4-{place}"') == 1 for place in range(3))
    assert text.index("Title 4-0") < text.index("Title 4-1") < text.index("Title 4-2") and len(long["segments"]) > 3


def test_each_arm_gets_its_own_prompt(serving):
    row = {"full": [1, 2, 3], "segments": [[4], [5, 6]], "rest": [7]}
    assert serving.prompt_token_ids(row, "full_prefill") == [1, 2, 3]
    assert serving.prompt_token_ids(row, "kv_packet") == [4, 5, 6, 7]


def test_examples_are_prefetched_in_order_and_their_files_removed(serving, tmp_path):
    class Builder:
        def build(self, row, directory):
            directory.mkdir(parents=True)
            (directory / "payload.kv").write_text("x")
            return {"kv_packet": {"id": row["id"]}}

    seen = []
    for row, transfers, directory in serving.prefetched(Builder(), [{"id": index} for index in range(7)], tmp_path / "work", workers=3, ahead=3):
        assert transfers == {"kv_packet": {"id": row["id"]}} and (directory / "payload.kv").exists()
        assert len(list((tmp_path / "work").iterdir())) <= 4
        seen.append(row["id"])
    assert seen == list(range(7)) and list((tmp_path / "work").iterdir()) == []
    assert [transfers for _, transfers, _ in serving.prefetched(None, [{"id": 1}], tmp_path, workers=1, ahead=1)] == [{}]


def test_the_harness_writes_handoffs_the_provider_accepts_from_exact_token_ids(serving, tmp_path):
    torch = pytest.importorskip("torch")
    from document_kv_cache.engine_adapters import read_engine_adapter_request_json
    from document_kv_cache.kvpack import PackChunk
    from document_kv_cache.models import KVCacheKey
    from document_kv_cache.artifact_identity import TokenContract

    class Generator:
        """The base generator's contract, writing each token's id as its KV."""

        model_revision = tokenizer_id = tokenizer_revision = generator_version = "test"
        rope_theta, rope_rotary_dim, pre_rope = 5_000_000.0, 128, True
        tokenizer = staticmethod(lambda text, **_options: pytest.fail(f"tokenized {text!r} instead of using the paper's ids"))

        def bind_layout(self, layout):
            self.layout = layout

        def generate(self, *, document, chunk, config, training_artifacts=None):
            ids = self.tokenizer(chunk.text, return_tensors="pt", add_special_tokens=False)["input_ids"][0]
            assert ids.dtype == torch.long
            payload = b"".join(bytes([int(token) % 251]) * self.layout.bytes_per_token for token in ids)
            key = KVCacheKey.for_document(
                model_id=config.model_id, lora_id=config.lora_id, prompt_template_version=config.prompt_template_version, document_id=document.document_id,
                chunk_type=chunk.chunk_type, chunk_id=chunk.chunk_id, content_hash=hashlib.sha256(payload).hexdigest(), artifact_identity=config.artifact_identity_for(self.layout),
                token_contract=TokenContract.from_token_ids(
                    tuple(ids.tolist()), tokenizer_id=config.tokenizer_id, tokenizer_revision=config.tokenizer_revision, add_special_tokens=False,
                    prompt_template_version=config.prompt_template_version,
                ),
            )
            return PackChunk(key=key, payload=payload, token_count=len(ids), dtype=self.layout.dtype, layout_version=self.layout.layout_version, storage_layout=self.layout.storage_layout)

    builder = serving.HandoffBuilder(Generator(), arms=("full_prefill", "vanilla_prefill", "infoflow_kv"), dtype="bfloat16", model_id="qwen3:4b-instruct")
    row = {"dataset": "hotpotqa", "id": "one", "segments": [[3, 1], [4, 1, 5]], "rest": [9], "question": [2, 6]}
    transfers = builder.build(row, tmp_path / "example")
    assert list(transfers) == ["vanilla_prefill", "infoflow_kv"]
    assert transfers["infoflow_kv"]["document_kv.question_token_ids"] == [2, 6]
    payload = Path(transfers["vanilla_prefill"]["document_kv.payload_uri"])
    assert transfers["infoflow_kv"]["document_kv.payload_uri"] == str(payload)
    size = builder.layout.bytes_per_token
    assert [payload.read_bytes()[index * size] for index in range(5)] == [3, 1, 4, 1, 5]
    for arm, params in transfers.items():
        record = read_engine_adapter_request_json(params["document_kv.handoff_json"])
        assert record["handle"]["cache_method"] == arm
        contracts = [segment["token_contract"] for segment in record["handle"]["segments"]]
        assert [contract["token_count"] for contract in contracts] == [2, 3]
    with pytest.raises(ValueError, match="run it without Vanilla KV's arms"):
        serving.HandoffBuilder(Generator(), arms=("kv_packet", "vanilla_prefill"), dtype="bfloat16", model_id="qwen3:4b-instruct")


def test_the_parity_job_keeps_each_run_once_and_stops_after_a_failure(parity_job, tmp_path, monkeypatch):
    script, wheel, prompts, adapter = (tmp_path / name for name in ("serve.py", "cachet.whl", "input.jsonl", "8_8.pt"))
    script.write_text(
        "import os, pathlib, sys\n"
        "option = lambda name: sys.argv[sys.argv.index(name) + 1]\n"
        "assert pathlib.Path(os.environ['ADAPTER']).read_text() == 'adapter' and os.environ['MODE'] == 'x'\n"
        "open(option('--output'), 'w').write(option('--arms'))\n"
        "raise SystemExit(4 if option('--arms') == 'bad' else 0)\n"
    )
    for path, text in ((wheel, "wheel"), (prompts, "{}"), (adapter, "adapter")):
        path.write_text(text)
    installs = []
    monkeypatch.setattr(parity_job, "install", lambda *args: installs.append(args) or (sys.executable, dict(parity_job.os.environ), {"gpu": "test"}))
    pinned = lambda path: f"{path}={_sha(path)}"  # noqa: E731

    def run(*names: str) -> int:
        runs = [{"name": name, "input": pinned(prompts), "arms": name, "max_model_len": 64, "files": {"ADAPTER": pinned(adapter)}, "env": {"MODE": "x"}} for name in names]
        return parity_job.main([
            "--run-label", "job", "--output-dir", str(tmp_path / "volume"), "--wheel", pinned(wheel), "--script", pinned(script), "--local-root", str(tmp_path / "node"),
            *(item for value in runs for item in ("--run", json.dumps(value))),
        ])

    assert run("one") == 0
    assert not (tmp_path / "node" / "job").exists()
    first = json.loads((tmp_path / "volume" / "one" / "complete.json").read_text())
    assert first["files"]["answers.jsonl"] == {"bytes": 3, "sha256": hashlib.sha256(b"one").hexdigest()}
    (tmp_path / "volume" / "one" / "answers.jsonl").write_text("kept")
    with pytest.raises(SystemExit, match="bad failed with 4"):
        run("one", "bad", "later")
    # The finished run was not repeated, and the failed one stopped what followed and the retry.
    assert (tmp_path / "volume" / "one" / "answers.jsonl").read_text() == "kept" and not (tmp_path / "volume" / "later").exists()
    with pytest.raises(SystemExit, match="job not started: job failed: SystemExit: bad failed with 4"):
        run("later")
    assert len(installs) == 2


def test_the_parity_job_merges_an_adapter_on_the_node_and_serves_the_result(parity_job, tmp_path, monkeypatch):
    files = [tmp_path / name for name in ("adapter.pt", "adapter_config.json", "serve.py", "cachet.whl", "input.jsonl")]
    for path in files:
        path.write_text(path.name)
    files[2].write_text("import pathlib, sys\noption = lambda name: sys.argv[sys.argv.index(name) + 1]\nopen(option('--output'), 'w').write(pathlib.Path(option('--served-model'), 'weights').read_text())\n")
    monkeypatch.setattr(parity_job, "install", lambda *args: (sys.executable, dict(parity_job.os.environ), {"gpu": "test"}))
    real, commands = parity_job.subprocess.run, []

    def run(command, **options):
        if "merge" not in command and "-c" not in command:
            return real(command, **options)
        commands.append(command)
        if "merge" in command:
            option = lambda name: Path(command[command.index(name) + 1])  # noqa: E731
            assert sorted(path.name for path in option("--adapter-dir").iterdir()) == ["adapter.pt", "adapter_config.json"]
            assert [path.name for path in option("--base-dir").iterdir()] == ["model"]
            option("--output-dir").mkdir()
            (option("--output-dir") / "weights").write_text("merged")
            (option("--output-dir") / READER_ADAPTER_SIDECAR).write_text("{}")
        else:
            (Path(command[-1]) / ".cache").mkdir(parents=True)
            (Path(command[-1]) / "model").write_text("base")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(parity_job.subprocess, "run", run)
    pinned = [f"{path}={_sha(path)}" for path in files]
    merge = {"base_model": "org/model", "base_revision": "abc", "adapter_files": pinned[:2], "source": "phase-a", "document_positions": "segment_start"}
    value = {"name": "local", "input": pinned[4], "arms": "attuner", "max_model_len": 64, "merge": merge}
    assert parity_job.main(["--run-label", "job", "--output-dir", str(tmp_path / "volume"), "--wheel", pinned[3], "--script", pinned[2], "--local-root", str(tmp_path / "node"), "--run", json.dumps(value)]) == 0
    assert (tmp_path / "volume" / "local" / "answers.jsonl").read_text() == "merged" and (tmp_path / "volume" / "local" / READER_ADAPTER_SIDECAR).exists()
    assert commands[0][-3:-1] == ["org/model", "abc"] and commands[1][-2:] == ["--document-positions", "segment_start"]


def test_the_parity_job_serves_the_pinned_base_model_unless_a_run_names_another(parity_job):
    run = {"name": "a", "arms": "full_prefill", "max_model_len": 64}
    command = parity_job.serve_command("python", Path("s.py"), run, Path("i"), Path("o"), Path("w"))
    assert command[command.index("--served-revision") + 1] == parity_job.REVISION == PLAN["kv_packet"]["model"].split("@")[1]
    merged = parity_job.serve_command("python", Path("s.py"), {**run, "served_model": "/merged", "end": 5, "recompute_tokens": 2250}, Path("i"), Path("o"), Path("w"))
    assert "--served-revision" not in merged and merged[-4:] == ["--end", "5", "--recompute-tokens", "2250"]


@pytest.fixture(scope="module")
def verifier():
    return _module("verify_paper_parity")


def _check(sizes: dict[str, int], method: str, *, bias: float = 0.0, full_bias: float = 0.0, seed: int = 0) -> dict:
    """Scores where Cachet and the authors' code disagree at random on a fifth of the examples, plus a bias."""

    rng = random.Random(seed)
    datasets = {}
    for dataset, size in sizes.items():
        cell = {"ids": [f"{dataset}-{index}" for index in range(size)], "cachet": {}, "authors": {}}
        for arm, shift in (("full_prefill", full_bias), (method, bias)):
            theirs = [rng.uniform(0.3, 0.7) for _ in range(size)]
            cell["authors"][arm] = theirs
            cell["cachet"][arm] = [score + shift + (rng.choice((-0.25, 0.25)) if rng.random() < 0.2 else 0) for score in theirs]
        datasets[dataset] = cell
    return {"datasets": datasets}


def _with_counts(check: dict) -> dict:
    """KV Packet's scores rounded to twentieths, with token counts that give them."""

    for cell in check["datasets"].values():
        cell["counts"] = {}
        for side in ("cachet", "authors"):
            hits = {arm: [round(score * 20) for score in scores] for arm, scores in cell[side].items()}
            cell["counts"][side] = {arm: [[count, 20 - count, 20 - count] for count in counts] for arm, counts in hits.items()}
            cell[side] = {arm: [count / 20 for count in counts] for arm, counts in hits.items()}
    return check


INFOFLOW_SIZES = {"2wikimqa": 199, "hotpotqa": 199, "musique": 199}


@pytest.mark.parametrize("bias, matches", ((0.0, True), (-0.06, False), (0.06, False)))
def test_a_method_matches_only_within_the_registered_margins(verifier, bias, matches):
    check = {**_check(INFOFLOW_SIZES, "infoflow_kv", bias=bias), "token_overlap": {dataset: [0.95] * 20 for dataset in INFOFLOW_SIZES}}
    result = verifier.check_statistics("infoflow_kv", check, resamples=400)
    assert result["conditions"]["full_prefill_agrees"] is True and result["matches"] is matches
    unsampled = verifier.check_statistics("infoflow_kv", check, resamples=0)
    assert unsampled["matches"] is None and unsampled["infoflow_kv"]["pooled"]["difference"] == result["infoflow_kv"]["pooled"]["difference"]


def test_full_prefill_or_other_tokens_alone_fail_a_method(verifier):
    overlap = {dataset: [0.95] * 20 for dataset in INFOFLOW_SIZES}
    shifted = {**_check(INFOFLOW_SIZES, "infoflow_kv", full_bias=0.05), "token_overlap": overlap}
    assert verifier.check_statistics("infoflow_kv", shifted, resamples=0)["matches"] is False
    other_tokens = {**_check(INFOFLOW_SIZES, "infoflow_kv"), "token_overlap": {**overlap, "musique": [0.5] * 20, "hotpotqa": [0.5] * 20}}
    result = verifier.check_statistics("infoflow_kv", other_tokens, resamples=0)
    assert result["median_token_overlap"] == 0.5 and result["conditions"]["same_tokens_chosen"] is False


def _gap_cell(share: float, seed: int) -> dict:
    rng = random.Random(seed)
    cell = {}
    for dataset, size in PLAN["gap"]["questions"].items():
        plain = [rng.uniform(0.1, 0.3) for _ in range(size)]
        full = [score + 0.4 for score in plain]
        cell[dataset] = {"ids": [str(index) for index in range(size)], "full_prefill": full, "vanilla_prefill": plain, "infoflow_kv": [score + 0.4 * share + rng.uniform(-0.05, 0.05) for score in plain]}
    return cell


def test_a_factor_is_a_cause_only_if_it_moves_the_closed_share_far_enough(verifier):
    gap = {"authors_setup": _gap_cell(0.9, 1), "our_setup": _gap_cell(0.6, 2), "short_documents": _gap_cell(0.6, 3), "prompt_on_authors_documents": _gap_cell(0.8, 4), "long_context": _gap_cell(0.8, 5)}
    result = verifier.gap_statistics(gap, resamples=300)
    assert result["closed_share"]["authors_setup"] == pytest.approx(0.9, abs=0.01)
    assert result["factors"]["short_documents"]["against"] == "authors_setup" and result["factors"]["long_context"]["against"] == "our_setup"
    assert {name: factor["cause"] for name, factor in result["factors"].items()} == {"short_documents": True, "prompt_on_authors_documents": False, "long_context": True}


def test_the_verifier_checks_the_whole_record(verifier, monkeypatch):
    monkeypatch.setattr(verifier, "RESAMPLES", 200)
    kv_packet = _with_counts(_check({dataset: 500 for dataset in PLAN["kv_packet"]["datasets"]}, "kv_packet", seed=3))
    record = {
        "record_type": verifier.RECORD_TYPE, "campaign_plan_sha256": _sha(EVIDENCE_DIR / "campaign-plan.json"), "checks": {"kv_packet": kv_packet},
        "gap": {"authors_setup": _gap_cell(0.9, 1), "our_setup": _gap_cell(0.6, 2)},
        "gap_metric": {"our_setup": {"authors": _gap_cell(0.5, 6)}},
    }
    record["derived"] = verifier.derive(record, resamples=200)
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    assert verifier.verify(record) == [] and verifier.verify(record, bootstrap=False) == []
    assert record["derived"]["gap_metric"]["our_setup"]["authors"] == pytest.approx(0.5, abs=0.01)
    niah = kv_packet["datasets"]["niah"]
    assert record["derived"]["checks"]["kv_packet"]["pooled_f1"]["niah"]["cachet"]["kv_packet"] == pytest.approx(sum(niah["cachet"]["kv_packet"]) / 500, abs=1e-6)
    record["derived"]["checks"]["kv_packet"]["matches"] = not record["derived"]["checks"]["kv_packet"]["matches"]
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    assert verifier.verify(record) == ["checks differs from the values derived from the rows"]
    niah["counts"]["cachet"]["kv_packet"][0] = [1, 0, 0]
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    assert verifier.verify(record) == ["kv_packet: niah has a score that its token counts do not give"]
    niah["ids"].pop()
    record["closed_record_sha256"] = verifier.closed_sha256(record)
    assert any("niah holds 499 examples" in issue for issue in verifier.verify(record))


def test_the_unregistered_comparisons_are_labelled_and_recomputed(verifier):
    gap = {name: _gap_cell(share, seed) for name, share, seed in (("authors_setup", 0.9, 1), ("short_documents", 0.7, 2), ("prompt_on_authors_documents", 0.95, 3), ("long_context", 0.4, 4))}
    comparison = verifier.document_comparison(gap, resamples=200)
    assert comparison["registered"] is False and comparison["change"] == pytest.approx(-0.55, abs=0.02) and comparison["ci95"][0] < comparison["change"] < comparison["ci95"][1]
    # Prompts that lost their answer are left out of both cells.
    kept = {dataset: [str(index) for index in range(100)] for dataset in PLAN["gap"]["questions"]}
    for dataset in kept:
        gap["short_documents"][dataset]["infoflow_kv"][150] = -50.0
    assert verifier.kept_answer_shares(gap, kept)["change"] == pytest.approx(-0.2, abs=0.02)


def test_the_committed_record_verifies_and_gives_the_readmes_numbers(verifier):
    record = json.loads((EVIDENCE_DIR / "paper-parity.json").read_text(encoding="utf-8"))
    assert verifier.verify(record, bootstrap=False) == []
    assert {name: check["matches"] for name, check in record["derived"]["checks"].items()} == dict.fromkeys(("infoflow_kv", "kv_packet", "attuner_local", "attuner_true"), True)
    readme = (EVIDENCE_DIR / "README.md").read_text(encoding="utf-8")
    assert record["closed_record_sha256"] in readme and f"{record['gpu_hours']['total']:.2f}\nGPU-hours" in readme

    def signed(value: float) -> str:
        return f"{value:+.3f}".replace("-", "\u2212")

    for name, check in record["derived"]["checks"].items():
        method = verifier.CHECKS[name]
        for dataset, cell in check[method]["datasets"].items():
            means = check["means"][dataset]
            row = f"| {means['cachet'][method]:.3f} / {means['authors'][method]:.3f} | {signed(cell['difference'])} [{signed(cell['ci95'][0])}, {signed(cell['ci95'][1])}] |"
            assert row in readme, (name, dataset, row)
