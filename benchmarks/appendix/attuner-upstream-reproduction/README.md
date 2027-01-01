# Attuner Upstream Reproduction On Qwen3-4B

Status: **complete; Attuner's Qwen3-4B result reproduced, and the next phase
trains on true positions.** The setting, steps, and decision rules below were
committed in `33a4f800c72ad007a63cac8b71f6cb65eebe4712` before any GPU run and
amended after the pilot in `0a5d1f39faf7c912a8728669751d919f067891b3` and
`99fc2867c796aa2501a754ac6e3b60e4bb335bcd`. The verifier was committed in
`2b6aa137493df1593348626770e068c83f7c1cc0`, before any evaluation result
existed. The [results](#results) follow them.

[Attuner](https://arxiv.org/abs/2609.36722) trains a rank-8 LoRA on the query
projections so a model can read documents whose KV was cached alone. Before
Cachet changes anything for it, this run reproduces the paper's Qwen3-4B results
with the authors' code, as step 1 of the GPU escalation path in
[`docs/adding-a-kv-method.md`](../../../docs/adding-a-kv-method.md). Its result
decides Attuner's `upstream_reproduction` lifecycle field. A position ablation
decides how the adapter for Cachet's model is trained.

## What Is Reproduced

The paper's Table 2 on Qwen3-4B (F1 for MuSiQue, accuracy elsewhere):

| Method | MuSiQue | PersonaMem-v2 | TheoremQA | CHAMP |
| --- | ---: | ---: | ---: | ---: |
| Full prefill | 61.01 | 53.28 | 71.22 | 69.06 |
| Documents cached alone, no adapter (PIC) | 48.69 | 50.34 | 66.80 | 64.13 |
| Attuner | 58.06 | 51.86 | 68.81 | 68.16 |

MuSiQue is the official answerable dev set with its supporting paragraphs only
(2,417 examples), PersonaMem-v2 has 5,000, TheoremQA 747, and CHAMP 223.
BigCodeBench, Table 2's third in-domain task, is not evaluated: its scorer runs
model-written code in local subprocesses, upstream's README says its guard is not
a sandbox, and the node holds workspace credentials. Its synthetic training tasks
still go into the training mixture, since training runs no code. LogicBench and
MedCalc-Bench are outside Table 2 and are not evaluated.

## Fixed Setting

| Field | Value |
| --- | --- |
| Upstream code | `github.com/EIT-NLP/Agentic-Context-KV-Reuse` at `249045b4c91f7b275f61b4fb4c0e6ca5e015578b` (Apache-2.0), as a `git archive` with SHA-256 `7c06d29508d7b92b1eb4dd73650a6aeea7b7e15add9ff4fd79d605da3bccd608` |
| Config | Upstream `configs/qwen3_4b.yaml`, unmodified |
| Model | `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`, bfloat16, thinking off |
| Environment | uv-managed Python 3.11 virtualenv with upstream's README installs: torch 2.8.0, the package (transformers 4.57.1), its vendored SR-Agents, and tensorflow-cpu 2.20.0 |
| Hardware | The dedicated single-node `g6e.8xlarge` (one NVIDIA L40S) on Databricks Runtime 18.x |
| Decoding | Upstream's: greedy, up to 512 tokens for MuSiQue, 2,048 for PersonaMem-v2, and 4,096 otherwise |
| Teacher answers | Upstream's: greedy full prefill of the same model, up to 256 tokens for MuSiQue and PersonaMem-v2 and 1,024 for BigCodeBench |
| Training | Upstream's: rank 8, alpha 16, query projections in layers 0–35, AdamW at 2e-4, global batch 16, one epoch over its 12,000-request mixture, forward KL to the full-prefill distribution |

The run departs from upstream's README in these ways:

- It uses one GPU instead of two. Upstream's trainer then sets gradient
  accumulation to keep the global batch at 16.
- Upstream's conda environment supplies Python 3.11 and three system libraries
  (libsndfile, libgl, libglib). Here a uv-managed Python 3.11 gets the same pip
  installs, and the system libraries are the runtime's.
  `OPENSSL_FORCE_FIPS_MODE` is removed when it is `0`, because the OpenSSL that
  opencv-python-headless bundles aborts otherwise.
- Upstream downloads SRA-Bench and PersonaMem-v2 at their latest revisions and
  PersonaMem-v2's `inference.py` from its main branch. The run records the
  revisions and SHA-256s it got; [`campaign-plan.json`](campaign-plan.json) has
  the ones seen at pre-registration. MuSiQue comes from the official Google
  Drive archive. If that download fails, the official files come from their
  Hugging Face mirror at a pinned revision, as upstream's README allows. Either
  way, both files must match the official SHA-256s.

## Steps

| Step | Upstream command, from the repository root | Purpose |
| --- | --- | --- |
| `setup` | (installs and the model snapshot above) | Environment |
| `prepare` | `python -m attuner.prepare --download` | Data |
| `pilot` | `attuner.benchmark --datasets musique --methods full,pic --limit 500`, and `--methods full --limit 50` on TheoremQA, CHAMP, and PersonaMem-v2 | Sanity check and cost projection |
| `collect` | `attuner.benchmark --collect` | Teacher answers |
| `train` | `torchrun --standalone --nproc_per_node=1 -m attuner.train` | The adapter |
| `eval` | `attuner.benchmark` with `full,pic` on the four datasets, `position_oracle` on MuSiQue, and `pic_attuner --adapter` on the four datasets | Reproduction numbers |
| `train_pos` | `attuner.train` with `configs/qwen3_4b_pic_pos.yaml` in the patched copy | Ablation adapter |
| `eval_pos` | `attuner.benchmark --methods pic_pos_attuner` on MuSiQue and CHAMP in the patched copy | Ablation numbers |

[`attuner_job.py`](attuner_job.py) runs the steps as Databricks jobs on the node.
It mirrors logs, status, and per-example scores to a Unity Catalog Volume.
Predictions, teacher answers, and adapters stayed on the node's local disk.
**Correction (2026-12-23):** this file first said they were also on the Volume. The job never
copied them there, and they were lost when the node was terminated.
[`paper-parity/`](../paper-parity/) retrains the adapters.

## Position Ablation

Upstream's student reads each document's cache at local positions, encoded alone
from position 0 (the paper's "PIC"). Cachet's Vanilla KV injects documents at
their true positions (the paper's "PIC-Pos"). The patch
[`pic_pos_attuner.patch`](pic_pos_attuner.patch) adds one method,
`pic_pos_attuner` (PIC-Pos caches read with the adapter). It also adds a
`student_method` training setting and a config that selects that method, and
changes nothing else. A second adapter is trained with it, on the same data and
settings, and evaluated on MuSiQue and CHAMP. The patched copy is kept separate
from the unpatched one, which produces every reproduction number.

## Decision Rule

`upstream_reproduction` becomes `reproduced` if all three hold:

1. On MuSiQue, the 95% interval of mean(Attuner − PIC) F1, paired by example,
   lies above 0.
2. Attuner's MuSiQue F1 is within 3.0 of the paper's 58.06.
3. Full prefill is within 3.0 of the paper on MuSiQue (61.01) and on
   PersonaMem-v2 (53.28).

Otherwise it becomes `not_reproduced`, and this README reports which criterion
failed. Paired intervals use 10,000 bootstrap draws over examples, seed
260936722, and percentile 95% intervals.

The geometry rule for the next phase: the adapter for Qwen3-4B-Instruct-2507 is
trained on true positions (PIC-Pos) unless the PIC-Pos adapter's MuSiQue F1 is
more than 1.5 below the PIC adapter's. In that case it is trained on local
positions.

Reported without entering the decision: all four datasets for full prefill, PIC,
and Attuner, with paired Attuner − PIC and Attuner − full prefill intervals;
PIC-Pos without an adapter on MuSiQue; the ablation adapter on MuSiQue and CHAMP;
each step's run time; and output-token counts.

## Rules

- The pilot runs first. If full prefill's F1 on the first 500 MuSiQue examples is
  more than 5.0 from 61.01, nothing else runs until the cause is found. The pilot's
  per-token times and output lengths project the remaining steps' GPU-hours. If the
  projection passes 90, the run stops before teacher collection and the user is
  asked.
- A step that fails for any reason other than losing the node is rerun once;
  upstream's commands resume where they stopped. A second failure stops the run.
- If the decision rule fails, the next phase does not start until the results are
  reviewed with the user.

## Budget

GPU-hours are node-hours × GPUs per node. The node is the user's dedicated
single-GPU `g6e.8xlarge`, which runs whether or not jobs do, so each job's run
time is recorded under the workload `attuner-reproduction`, capped at 100
GPU-hours, failed jobs included.

## Amendment After The Pilot (2026-12-17)

The design, decision rule, and geometry rule are unchanged. Setup and data
preparation matched every pin: dataset revisions as pre-registered, MuSiQue from
Google Drive matching the official SHA-256s, and `pip check` clean. The pilot
used 1.09 GPU-hours.

- **The pilot gate fired, and its cause is the subset.** Full prefill scored 66.8
  F1 on the first 500 MuSiQue examples, 5.8 above the paper's full-set 61.01, and
  PIC scored 52.2 against 48.69. The official dev file is ordered by question type,
  and its first 500 examples are all 2-hop questions, the easiest kind; the full
  set adds 1,165 three- and four-hop questions. To confirm on the full set, the
  evaluation step's full-prefill MuSiQue run is brought forward as its own step,
  `eval_musique_full`. It writes to the evaluation step's output directory, and
  upstream's benchmark reuses those predictions there instead of generating them
  again.
- **The cost projection passed 90 GPU-hours.** Generation runs at about 40 ms per
  output token, and full prefill wrote 478, 352, and 282 tokens on average on the
  first 50 CHAMP, PersonaMem-v2, and TheoremQA examples. That projects about 125
  GPU-hours for the run, about 61 of them for PersonaMem-v2's evaluation. As the
  rules require, teacher collection waits for the user's decision.
- **The user's decision: PersonaMem-v2 on a fixed random 1,000 of its 5,000
  examples.** Before the evaluation step runs upstream's benchmark, the driver
  swaps PersonaMem-v2's prepared test file for the subset and keeps the original
  beside it. The subset is `random.Random(260936722).sample` of the sorted instance
  ids, kept in file order. All three methods are evaluated on the same 1,000. The
  record holds both files' SHA-256s and the subset's id list. MuSiQue, TheoremQA,
  and CHAMP stay complete. The projection falls to about 78 GPU-hours.
  PersonaMem-v2's numbers now carry about ±3 points of sampling noise, and the
  decision rule's PersonaMem-v2 check applies to the subset.

## Run Notes (2026-12-17 to 21)

Nothing else changed. After the pilot, every step succeeded on its first attempt,
so none was rerun. Full prefill on all 2,417 MuSiQue examples scored 61.04 F1
against the paper's 61.01: 64.4 on the 2-hop questions, 60.1 on the 3-hop ones,
and 52.5 on the 4-hop ones. That confirms the pilot gate fired because of its
subset. Teacher collection took 34.5 hours and training 2.5 hours. Both adapters
ran 750 updates over all 12,000 requests, and their mean KL to the full-prefill
teacher over the last 64 requests fell from 0.35 to 0.086 (local positions) and
0.085 (true positions).

## Results

Decision: `upstream_reproduction`: **reproduced**. Attuner has no `MethodSpec`
yet. The next phase adds one with this field set from this record. Geometry rule:
**true positions**. The run used 76.30 of its 100 GPU-hours.

| File | Contents |
| --- | --- |
| [`attuner-upstream-reproduction.json`](attuner-upstream-reproduction.json) | Each method's per-example score on every evaluated example (MuSiQue answer F1, otherwise correctness), keyed by public instance id; the environment, dataset revisions, and PersonaMem-v2 subset hashes; each job's run-hours; and every statistic below. `closed_record_sha256` `3f234381056db3c89101761d64faaefc8b1601283f0fe05145d89782eee53d1e` |
| [`verify_attuner_reproduction.py`](verify_attuner_reproduction.py) | Recomputes every mean, paired interval, run-hour total, the decision, and the geometry rule from the record |

```bash
python benchmarks/appendix/attuner-upstream-reproduction/verify_attuner_reproduction.py
```

Scores, with the paper's Table 2 in parentheses (F1 for MuSiQue, accuracy
elsewhere; PersonaMem-v2 on its fixed random 1,000):

| Method | MuSiQue | PersonaMem-v2 | TheoremQA | CHAMP |
| --- | ---: | ---: | ---: | ---: |
| Full prefill | 61.04 (61.01) | 50.80 (53.28) | 71.89 (71.22) | 67.71 (69.06) |
| PIC | 48.75 (48.69) | 47.70 (50.34) | 68.27 (66.80) | 65.02 (64.13) |
| Attuner | 59.22 (58.06) | 50.90 (51.86) | 66.80 (68.81) | 68.61 (68.16) |
| PIC-Pos, no adapter | 49.39 | | | |
| Attuner trained on PIC-Pos caches | 57.76 | | | 69.06 |

Paired differences, in points, with 95% intervals over examples:

| Dataset | Comparison | Difference | 95% interval | Paper |
| --- | --- | ---: | ---: | ---: |
| MuSiQue | Attuner − PIC | +10.48 | [+8.83, +12.12] | +9.37 |
| MuSiQue | Attuner − full prefill | −1.82 | [−3.40, −0.23] | −2.95 |
| MuSiQue | PIC-Pos − PIC, no adapter | +0.64 | [−0.32, +1.62] | |
| MuSiQue | PIC-Pos adapter − PIC adapter | −1.46 | [−2.63, −0.30] | |
| PersonaMem-v2 | Attuner − PIC | +3.20 | [+0.60, +5.80] | +1.52 |
| PersonaMem-v2 | Attuner − full prefill | +0.10 | [−2.40, +2.50] | −1.42 |
| TheoremQA | Attuner − PIC | −1.47 | [−4.28, +1.34] | +2.01 |
| TheoremQA | Attuner − full prefill | −5.09 | [−7.63, −2.68] | −2.41 |
| CHAMP | Attuner − PIC | +3.59 | [−1.79, +8.97] | +4.03 |
| CHAMP | Attuner − full prefill | +0.90 | [−4.04, +5.83] | −0.90 |
| CHAMP | PIC-Pos adapter − PIC adapter | +0.45 | [−4.04, +5.38] | |

- **The decision.** All three criteria hold:
  - On MuSiQue, Attuner − PIC is +10.48 F1, with an interval of +8.83 to +12.12.
  - Attuner's MuSiQue F1 is 1.16 above the paper's.
  - Full prefill is 0.03 off the paper on MuSiQue and 2.48 off on PersonaMem-v2.
- **The geometry rule, a narrow call.** The adapter trained on true positions
  scores 1.46 F1 below the local-position adapter on MuSiQue, just inside the
  1.5 margin; its interval runs from 0.30 to 2.63 below. On CHAMP it scores 0.45
  above. So Qwen3-4B-Instruct-2507's adapter trains on true positions, the
  geometry Cachet's Vanilla KV injects. True positions alone do almost nothing
  without an adapter: PIC-Pos is 0.64 above PIC, as the paper reports.
- **TheoremQA falls short of the paper.** It is the one dataset where Attuner
  misses: 1.47 below PIC where the paper has it 2.01 above, and 5.09 below full
  prefill. TheoremQA has one skill per request and is outside the training
  mixture. It does not enter the decision.
- **PersonaMem-v2 sits low for every method.** All three methods score about 2.5
  points below the paper, consistent with sampling a fixed 1,000 of its 5,000
  examples. Attuner − PIC is +3.20 there.
- **Answers look like full prefill's again.** On MuSiQue, Attuner's answers
  average 55.8 tokens, against PIC's 23.8 and full prefill's 63.2. Answer exact
  match is 47.54 for Attuner, 35.29 for PIC, and 49.40 for full prefill.

| Job | Steps | GPU-hours |
| --- | --- | ---: |
| `1a-r1` | `setup`, `prepare`, `pilot` | 1.09 |
| `1a-r2` | `eval_musique_full` | 1.60 |
| `1a-r3` | `collect`, `train` | 37.02 |
| `1a-r4` | `eval`, `train_pos`, `eval_pos` | 36.43 |
| 26 diagnostic jobs | Progress checks on the node | 0.15 |
| Total | | 76.30 |
