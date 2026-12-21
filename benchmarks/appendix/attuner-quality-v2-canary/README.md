# Attuner Adapters For Qwen3-4B-Instruct-2507: Training And Transformers Canary

Status: **complete; G1 passed.** The training data, recipe, and decision rule
below were committed in `ff8587471a2a36a84b6b7e2b95cb4a128b8f840e` before any
GPU run and are unchanged; the [results](#results) follow them.

The [Attuner reproduction](../attuner-upstream-reproduction/) reproduced the
paper's Qwen3-4B result with the authors' code. Its geometry rule chose true
positions: the adapter for Cachet's model reads documents at the positions
Cachet's Vanilla KV injects. This run trains adapters for Qwen3-4B-Instruct-2507
on Cachet's Quality v2 prompts and Vanilla KV segmentation. Before any serving
change is validated, it checks in Transformers that they beat Vanilla KV. This is
part one of the plan's Phase 1B; the vLLM canary that follows has its own folder.

## What Is Trained

Attuner reads per-document caches through a rank-8 LoRA on the query projections.
It can only change results where those caches differ from full prefill, which
needs more than one document:

| Dataset | Documents per example | Adapter |
| --- | ---: | --- |
| HotpotQA | 10 | Trained on 4,000 distractor-train examples |
| MuSiQue | 20 | Trained on 4,000 answerable-train examples |
| NIAH | 1 (the haystack) | None |
| Biography | 1 | None |

In Cachet's Vanilla KV the system prompt rides on the first document's segment.
So an example with one document has a single segment computed exactly as full
prefill computes it. Attuner's KL objective is then zero from the first step, and
Adam's normalized steps would only fit noise. On those datasets Attuner serves
the base weights, and its answers are Vanilla KV's by construction. A mixed
adapter, trained on the union of the two training sets (8,000 examples), is
measured beside the per-dataset adapters. The plan's headline comparison uses the
per-dataset ones.

## Fixed Setting

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 |
| Training data | Sampled with `random.Random(260936722).sample` of the sorted example ids, kept in file order: 4,000 from HotpotQA's distractor train files (`hotpotqa/hotpot_qa` at `1908d6af…`, after dropping the one row whose answer is not already trimmed) and 4,000 from MuSiQue's answerable train file (official SHA-256 `83a75b1e…`). Quality v2 evaluates HotpotQA's validation set and MuSiQue's dev set, so no training example is ever scored |
| Prompts | Cachet's Quality v2 prompts, and Vanilla KV's segmentation by Cachet's own code. Every example's segments compose to an exact leading prefix of its served prompt, the check Cachet's handoff generation applies |
| Student | Each segment encoded alone with the adapter off, at its true positions. The rest of the prompt and the response are run with the adapter on. This is what Cachet's vLLM path serves with complete prefix coverage and merged weights |
| Teacher answers | The same model's greedy full-prefill answers, up to 256 tokens |
| Recipe | Attuner's: rank 8, alpha 16, query projections in layers 0–35, AdamW at 2e-4 with weight decay 0.01, gradient clipping at 1.0, global batch 16, one epoch, seed 20260918, forward KL from full prefill to the student over the teacher's response tokens |
| Harness | [`attuner_cachet.py`](attuner_cachet.py), adapted from the authors' code at `249045b4` (Apache-2.0, [`ATTUNER_LICENSE`](ATTUNER_LICENSE)). [`build_training_data.py`](build_training_data.py) builds its inputs on CPU, and [`canary_job.py`](canary_job.py) runs it on the dedicated L40S node in the reproduction's environment (torch 2.8.0, transformers 4.57.1) |

On CPU, with a tiny random Qwen3, the harness gave these results:

- A one-segment prompt gives the same logits under Vanilla KV and full prefill,
  and its initial KL is exactly 0.
- A segment's values are the same at any offset to within 2e-7. So encoding at
  true positions is equivalent to rotating keys at injection.
- Training lowers the KL, changes only the LoRA weights, and a reloaded adapter
  reproduces the student's logits exactly.

## Canary

The 654 examples of KV Packet's vLLM canary: the first 200 HotpotQA, MuSiQue, and
Biography examples and the first 54 NIAH examples (six per length and depth cell)
of the staged Quality v2 inputs. These are the files with the SHA-256s recorded
in [KV Packet's Transformers canary](../kv-packet-quality-v2-canary/). Arms,
greedy up to 256 tokens and scored by Quality v2's parser and scorers:

- full prefill and Vanilla KV on all four datasets;
- Attuner with the per-dataset adapter on HotpotQA and MuSiQue;
- Attuner with the mixed adapter on HotpotQA and MuSiQue.

## Decision Rule

G1 passes if, on HotpotQA and on MuSiQue, the 95% interval of mean(Attuner −
Vanilla KV) of the primary metric (paired by example, per-dataset adapter) lies
above 0. Intervals use an example-level paired bootstrap with 10,000 resamples,
seed 260936722, and percentile 95% intervals.

If G1 fails, the vLLM integration's GPU runs do not start, and the result is
reviewed with the user.

Reported without entering the decision:

- Attuner − full prefill;
- the mixed adapter against Vanilla KV and against the per-dataset adapter;
- Vanilla KV − full prefill on every dataset, including NIAH and Biography, where
  the two compute the same prefix;
- teacher answer lengths and how often they hit the cap;
- each adapter's training KL;
- run-hours.

## Rules

- The first step runs teacher answers for the first 100 examples of each training
  set. If more than a quarter of them hit the 256-token cap, the run stops and the
  answer format is reviewed before training.
- A step that fails for any reason other than losing the node is rerun once. A
  second failure stops the run.

## Budget

Phase 1B is capped at 80 GPU-hours, this run and the vLLM canary together. GPU-hours
are node-hours × GPUs per node. On the dedicated single-GPU node, each job's run
time is recorded, failed jobs included, under the workload `attuner-integration`.
This run should take about 8: teacher answers for 8,000 examples about 3, the three
adapters about 3, and the canary about 1. If its projection passes 25, it stops and
the user is asked.

## Results

Decision: G1 **passed** (`attuner_beats_vanilla`). Attuner beat Vanilla KV by
0.16 exact match on HotpotQA and by 0.055 answer exact match on MuSiQue, and
both intervals lie above zero. The evidence record is
[`attuner-quality-v2-canary.json`](attuner-quality-v2-canary.json)
(`closed_record_sha256`
`bf4eb120fa5407dc48b8a88e45b88ebab1b4c99271568e3fd5bfb20de4c6b31d`). For each
example and arm it keeps the primary score, F1 for HotpotQA and MuSiQue, the
parser status, the completion length and finish reason, and the first 16 hex
characters of the SHA-256 of the prompt's token ids and of the output text. It
has no prompts, documents, answers, or model output.
[`verify_attuner_canary.py`](verify_attuner_canary.py) recomputes every
statistic, the criterion, and the decision from those rows:

```bash
python benchmarks/appendix/attuner-quality-v2-canary/verify_attuner_canary.py
```

### Answer Quality

Mean primary metric with 95% bootstrap intervals:

| Dataset | Metric | Full prefill | Vanilla KV | Attuner | Attuner, mixed adapter |
| --- | --- | ---: | ---: | ---: | ---: |
| HotpotQA | Exact match | 0.510 [0.440, 0.580] | 0.210 [0.155, 0.270] | 0.370 [0.305, 0.440] | 0.370 [0.305, 0.435] |
| MuSiQue | Answer exact match | 0.225 [0.170, 0.285] | 0.010 [0.000, 0.025] | 0.065 [0.035, 0.100] | 0.095 [0.055, 0.140] |
| Biography | Exact match | 0.040 [0.015, 0.070] | 0.045 [0.020, 0.075] | | |
| NIAH | Accuracy | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | | |

Paired differences:

| Dataset | Attuner − Vanilla | Attuner − full prefill | Vanilla − full prefill | Mixed − Vanilla | Mixed − Attuner |
| --- | ---: | ---: | ---: | ---: | ---: |
| HotpotQA | +0.160 [+0.090, +0.230] | −0.140 [−0.215, −0.065] | −0.300 [−0.370, −0.225] | +0.160 [+0.090, +0.230] | +0.000 [−0.045, +0.045] |
| MuSiQue | +0.055 [+0.025, +0.090] | −0.160 [−0.220, −0.100] | −0.215 [−0.275, −0.155] | +0.085 [+0.045, +0.130] | +0.030 [−0.005, +0.065] |
| Biography | | | +0.005 [+0.000, +0.015] | | |
| NIAH | | | +0.000 [+0.000, +0.000] | | |

- **Attuner against Vanilla KV:** it won 44 HotpotQA examples and lost 12, and
  won 11 MuSiQue examples and lost none.
- **Against full prefill:** Attuner closes 53% of Vanilla's gap on HotpotQA
  (0.16 of 0.30) and 26% on MuSiQue (0.055 of 0.215). On the same examples, KV
  Packet's [Transformers canary](../kv-packet-quality-v2-canary/) measured 0.36
  and 0.07 for KV Packet with upstream's adapters.
- **The mixed adapter** matches the HotpotQA adapter on HotpotQA and is 0.03
  ahead of the MuSiQue adapter on MuSiQue, an interval that includes zero.
- **F1** gives the same ordering. Attuner − Vanilla is +0.216 [+0.143, +0.288]
  on HotpotQA and +0.078 [+0.044, +0.114] on MuSiQue.
- **One-document prompts.** On Biography and NIAH, Vanilla KV's single segment is
  full prefill's prefix, computed in a separate forward pass. Their answers are
  identical on 188 of 200 Biography and all 54 NIAH examples. The other 12
  Biography answers differ because the two passes add up floating-point values
  in a different order, and one of them changes its score.

This harness's full prefill and Vanilla KV give the same per-example score as KV
Packet's Transformers canary, which ran the same model on the same examples with
its own code, on 198 to 200 of the 200 examples of every dataset (all 54 for
NIAH).

### Answer Format

| Dataset | Answer parsed (full / Vanilla / Attuner / mixed) | Hit the 256-token cap | Mean completion tokens |
| --- | ---: | ---: | ---: |
| HotpotQA | 100% / 94.0% / 100% / 100% | 0% / 1.0% / 0% / 0% | 17.5 / 29.2 / 13.7 / 14.0 |
| MuSiQue | 100% / 86.5% / 100% / 100% | 0% / 4.5% / 0% / 0% | 23.1 / 97.8 / 20.0 / 16.3 |

Attuner keeps full prefill's answer format, while Vanilla loses the
`<final_answer>` block on up to 13.5% of MuSiQue answers and runs to the token
cap on 4.5%.

### Training

| Adapter | Examples | Updates | KL, first 10 updates | KL, last 10 updates | Training time | Adapter SHA-256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| HotpotQA | 4,000 | 250 | 0.439 | 0.169 | 59 min | `7cb2a6523303dff36c33ebc792a99dce442a7a43c574a12318bb61a9c7629881` |
| MuSiQue | 4,000 | 250 | 0.833 | 0.237 | 89 min | `54afa1c8ba950e8d9179df36f102c626173e367ac0e80e0c3efa6c694f5c6963` |
| Mixed | 8,000 | 500 | 0.711 | 0.161 | 144 min | `89ddc58506e477208928ad60edb30995ffa5036f7f0c795fc456bbb1433715d7` |

Teacher answers: 4,000 per training set, none at the 256-token cap, with a
median of 12 tokens on HotpotQA and 13 on MuSiQue. The 100-example pilot passed
its rule (none capped).

### Jobs And Cost

| Job | Steps | Result | Run-hours |
| --- | --- | --- | ---: |
| `1b-r1` | setup, teacher pilot | failed: the answer file's directory did not exist; fixed in `23414e6` | 0.01 |
| `1b-r2` | setup, teacher pilot | succeeded | 0.06 |
| `1b-r3` | teachers, training, canary | succeeded | 7.81 |

The run used 7.88 GPU-hours, plus 0.01 for two diagnostic jobs that read the
training logs, under the projection's 8. Every job ran on the dedicated
`g6e.8xlarge` node (NVIDIA L40S) with torch 2.8.0+cu128 and transformers 4.57.1.
