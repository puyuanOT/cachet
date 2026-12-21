# Attuner Adapters For Qwen3-4B-Instruct-2507: Training And Transformers Canary

Status: **pre-registered; runs pending.** This file fixes the training data, the
recipe, and the decision rule before any GPU run. Results are added below them
without changing any of them.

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
