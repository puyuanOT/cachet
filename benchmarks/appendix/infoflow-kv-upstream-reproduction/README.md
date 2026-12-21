# InfoFlow KV Upstream Reproduction (Qwen3-14B)

Status: **pre-registered; runs pending.** This file fixes the setting, the decision
rule, and the stop rules before any GPU run. Results are added below them without
changing any of them.

InfoFlow KV ([arXiv 2603.05353](https://arxiv.org/abs/2603.05353)) reuses
documents' independently computed KV and, per request, recomputes the 15% of
context tokens the question attends to most. This run reproduces the paper's
Qwen3-14B passage-split result (Table 3) with the authors' own code before Cachet
adds a selective-recompute path. It is step 1 of the
[OpenTable GPU escalation path](../../../docs/adding-a-kv-method.md#opentable-gpu-escalation-path)
and decides InfoFlow KV's `upstream_reproduction` lifecycle field.

## What Runs

| Field | Value |
| --- | --- |
| Code | [`tx467/InfoFlow-KV`](https://github.com/tx467/InfoFlow-KV) at `725b75cc44870513c79fa7450944df2fd62f37e5` (MIT), as a `git archive` tarball with SHA-256 `0f8b04f02e70510e32b7170fa5bf5e279da255ab15437c4863930ca9865bebf7`, unmodified for Qwen3-14B |
| Harness | The single-GPU driver `llm/scripts/inference_with_recompute_kv.py`, with one generated config per dataset: passage split, a 15% budget, the harness's default scoring layers for Qwen (22–25), up to 32 new tokens, one chunk per prefill batch, and the first example as the harness's warm-up, which it runs but does not score (199 scored per dataset) |
| Arms | `baseline` (full prefill), `no_recompute` (the reassembled chunk caches), `guided_recompute` with `norm` scoring (the paper's InfoFlow KV, "Our"), and `cacheblend` (the harness's CacheBlend arm) |
| Model | `Qwen/Qwen3-14B` at `40c069824f4251a91eefaf281ebe4c544efd3e18`, bfloat16, FlashAttention-2, thinking turned off as the harness's Qwen chat suffix does |
| Environment | The authors' pins in a uv-managed Python 3.10 virtualenv: torch 2.4.0+cu121, transformers 4.53.0, flash-attn 2.6.3 (the authors' prebuilt `cu123torch2.4cxx11abiFALSE` wheel), FlashInfer 0.2.0.post1 (`cu121torch2.4`), accelerate 1.10.0, numpy 1.26.4, rouge-score 0.1.2 |
| Data | LongBench (`zai-org/LongBench` at `5e628be450b7e67fb7ae6e201bd6d8f7056f7672`, `data.zip` SHA-256 `cb45b11a4133c6bc1d6a44b0f8e701335ff1e543195db1103472e575857f7f64`): 2WikiMQA, HotpotQA, MuSiQue, and NarrativeQA, 200 examples each. The first three are byte-identical to the files the repository bundles |
| Scoring | The harness's F1: its answer parser, then token-level F1 against each reference, taking the maximum |
| Hardware | The team's dedicated Databricks `g6e.8xlarge` node (one NVIDIA L40S, 48 GB) |
| Driver | [`infoflow_job.py`](infoflow_job.py) runs the steps on the node and copies each arm's per-example F1 and timings, without any text, to the team's Volume |

The paper's Table 3, passage split, F1:

| Arm | 2WikiMQA | MuSiQue | HotpotQA | NarrativeQA |
| --- | ---: | ---: | ---: | ---: |
| Full prefill | 0.5161 | 0.3718 | 0.5922 | 0.1654 |
| No recompute | 0.1162 | 0.1012 | 0.3059 | 0.2078 |
| InfoFlow KV | 0.5019 | 0.3386 | 0.5954 | 0.2288 |
| CacheBlend | 0.4330 | 0.2765 | 0.5738 | 0.2197 |

## Decision Rule

`upstream_reproduction` becomes `reproduced` if both hold, and
`not_reproduced` otherwise:

1. InfoFlow KV's mean F1 is within ±0.03 of the paper's on at least three of the
   four datasets.
2. On HotpotQA, MuSiQue, and 2WikiMQA, the 95% interval of mean(InfoFlow KV − no
   recompute) lies above 0.

Intervals use an example-level paired bootstrap with 10,000 resamples, seed
260305353, and percentile 95% intervals. If the result is `not_reproduced`, the
run stops and is reported before any work on Phase 2B.

Reported without entering the decision:

- every arm's mean F1 with its interval, and its difference from the paper;
- CacheBlend − no recompute, InfoFlow KV − CacheBlend, and InfoFlow KV − full
  prefill;
- each arm's median time to first token as the harness measures it (including
  chunk prefill), the extraction, scoring, and recompute times, and the number of
  recomputed positions;
- run-hours.

## NarrativeQA And GPU Memory

NarrativeQA's stories are long: 31,296 Qwen tokens at the median and 65,301 at
most, against at most 17,824 for the other three datasets. Qwen3-14B's weights take
about 30 GB of the L40S's 48 GB, and the longest stories may not fit the rest. So,
after the pilot and before the full runs, every arm runs on NarrativeQA's three
longest stories by LongBench's `length` field (the longest is the warm-up).

If any arm runs out of GPU memory there, NarrativeQA runs instead with the
harness's own `max_context_tokens` set to 32,768, which keeps each story's first
32,768 tokens. Its comparison with the paper is then reported but cannot count
toward rule 1, which then requires all three of 2WikiMQA, HotpotQA, and MuSiQue.
If the truncated run also runs out of memory, the run stops and the user is asked.

## Amendment 1: NarrativeQA Runs Truncated (Before The Full Runs)

The pilots of 2WikiMQA, HotpotQA, and MuSiQue passed, every arm scoring all 19
examples. The NarrativeQA pilot ran out of GPU memory in the full-prefill arm on
its fifth story, 36,972 tokens long. The harness's full-prefill path computes
logits for every prompt position, 10.5 GiB at that length, beside the model's
27.5 GiB of weights and the KV cache; a 31,395-token story fit with about 1 GiB
to spare. Every longer story would fail the same way, and the probe's stories are
65,301 tokens, so the probe was not run: the case its fallback covers has
occurred. As fixed above:

- NarrativeQA runs with the harness's `max_context_tokens` set to 32,768;
- its comparison with the paper is reported but does not count toward rule 1,
  which requires all three of 2WikiMQA, HotpotQA, and MuSiQue;
- if the truncated run also runs out of memory, the run stops and the user is
  asked.

The secondary runs use the same truncated NarrativeQA, so both models see the
same inputs. The driver's `--narrativeqa-max-context-tokens` applies the
truncation to every NarrativeQA run.

## Amendment 2: More Nodes, Same GPU (Before Any NarrativeQA Or Qwen3-4B Run)

The user allowed on-demand nodes beside the dedicated one, so independent runs
now go in parallel. Recorded after the 2WikiMQA scores were seen, while HotpotQA
was running, and before any full-run score for MuSiQue, NarrativeQA, or
Qwen3-4B. The code, inputs, configs, and decision rule do not change.

- **Nodes.** On-demand Databricks `g6e.8xlarge` job clusters: the dedicated
  node's type and GPU (one NVIDIA L40S) and its runtime (18.x GPU ML). Each builds
  the same pinned environment from the same inputs with the same driver, and
  terminates when its job ends. No run moves to an L4: Qwen3-4B on truncated
  NarrativeQA needs about 22 GiB for weights, logits, and KV alone.
- **Placement.** The dedicated node's running job finishes HotpotQA and then
  MuSiQue with Qwen3-14B, and is cancelled once MuSiQue's scores are saved, before
  it scores NarrativeQA. NarrativeQA with Qwen3-14B gets its own node. A dataset's
  two Qwen3-4B runs, with and without the sink token, always share one node. No
  run that has finished is run again.
- **Timings.** Every arm of a run shares one node and process, so timings are
  compared only within a run.
- **Capacity.** One cluster waits for a node at a time. A job that gets none, or
  waits more than 30 minutes, is resubmitted after a pause, at most four times;
  after that it waits for the dedicated node. A waiting job also moves to the
  dedicated node if that falls idle first.
- **Budget.** An on-demand job counts from its cluster request to its
  termination, including attempts lost to capacity. The 40 GPU-hour cap is
  unchanged.

## Amendment 3: The Qwen3-4B Patch Was Incomplete (Before Any Qwen3-4B Run)

The patch first committed fixed the head dimension but not the recompute
stage's output reshape, which uses the model's hidden size. Qwen3-4B's heads
total 4,096 values against a hidden size of 2,560, so InfoFlow KV and CacheBlend
would have failed. The patch now reshapes to the heads' total width. For
Qwen3-14B the two are equal, and its runs use the unpatched code.

This was found by reading the code while the Qwen3-4B jobs were queued, and none
had started. On CPU, with a tiny random Qwen3 whose heads do not add up to its
hidden size, the first patch fails in both arms as described, and the new one
runs all four arms with and without the sink token.

## Secondary: The Harness On Qwen3-4B-Instruct-2507

The same harness and files run with `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554`, the model Cachet serves, from a copy
with [`qwen3_4b_instruct.patch`](qwen3_4b_instruct.patch) applied:

- The harness computes the head dimension as the hidden size over the number of
  heads, 80 for this model, whose actual head dimension is 128. The patch reads
  the model config's `head_dim` when it has one. It also reshapes recomputed
  attention outputs to the heads' total width instead of the hidden size
  (Amendment 3).
- This model's chat template has no think block, so `INFOFLOW_NO_THINK=1` drops
  the empty one the harness appends for Qwen3.
- `INFOFLOW_NO_SINK=1` removes the sink token the harness prefills ahead of each
  chunk, so later chunks start at position 0, as in Cachet's Vanilla KV.

It runs twice, with and without the sink token, on all four datasets. The scoring
layers stay 22–25, 61–72% of this model's depth against 55–65% of Qwen3-14B's.
These runs are reported only. They are the upstream reference Phase 2B compares
Cachet's path with, and they measure how much the sink token matters.

## Rules

- **Pilot.** Every arm runs first on each dataset's first 20 examples (19
  scored). If any pilot run fails, the full runs do not start until the failure is
  understood.
- **Reruns.** A run that fails for any reason other than losing the node is rerun
  once. A second failure stops the run.
- **Excluded.** The paper's reorder variant ("Our+Reorder"), its EPIC arm, the
  fixed-chunk setting, and the sequence-parallel results are not run.

## Budget

This phase is capped at 40 GPU-hours under the workload `infoflow-reproduction`.
GPU-hours are node-hours × GPUs per node; on the dedicated single-GPU node, each
job's run time is recorded, failed jobs included. Expected: setup and the pilot
about 1.5, the memory probe 0.1, the Qwen3-14B runs about 6, and the Qwen3-4B runs
about 4, about 12 in all. The pilot's timings give a projection; if it passes 40,
the run stops and the user is asked.
