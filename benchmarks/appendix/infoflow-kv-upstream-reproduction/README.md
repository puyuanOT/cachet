# InfoFlow KV Upstream Reproduction (Qwen3-14B)

Status: **complete; not reproduced under the decision rule.** InfoFlow KV beat no
recompute on every counted dataset, but its MuSiQue F1 came out 0.0395 *above* the
paper's, outside the ±0.03 tolerance. See the [outcome](#outcome-stopped-by-the-decision-rule)
and the [remaining results](#remaining-results), which cannot change it.
The setting, the decision rule, and the stop rules were fixed before any GPU run, and
the outcome changes none of them.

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

## Outcome: Stopped By The Decision Rule

The Qwen3-14B runs of the three counted datasets finished, each with 199 scored
examples per arm. `upstream_reproduction` is **`not_reproduced`**:

1. **Within ±0.03 of the paper on all three (Amendment 1): failed.** InfoFlow KV is
   0.0058 below the paper on 2WikiMQA, 0.0241 above it on HotpotQA, and 0.0395 above
   it on MuSiQue.
2. **Better than no recompute: held** on all three, as the last table shows.

Mean F1, and in parentheses the difference from the paper:

| Arm | 2WikiMQA | HotpotQA | MuSiQue |
| --- | ---: | ---: | ---: |
| Full prefill | 0.5458 (+0.0297) | 0.6237 (+0.0315) | 0.3921 (+0.0203) |
| No recompute | 0.2891 (+0.1729) | 0.3780 (+0.0721) | 0.1903 (+0.0891) |
| InfoFlow KV | 0.4961 (−0.0058) | 0.6195 (+0.0241) | 0.3781 (+0.0395) |
| CacheBlend | 0.4664 (+0.0334) | 0.5702 (−0.0036) | 0.3462 (+0.0697) |

Paired differences with 95% intervals:

| Difference | 2WikiMQA | HotpotQA | MuSiQue |
| --- | ---: | ---: | ---: |
| InfoFlow KV − no recompute | +0.2071 [+0.1341, +0.2773] | +0.2415 [+0.1823, +0.3014] | +0.1878 [+0.1264, +0.2486] |
| InfoFlow KV − CacheBlend | +0.0297 [−0.0126, +0.0716] | +0.0493 [+0.0177, +0.0834] | +0.0319 [−0.0081, +0.0735] |
| InfoFlow KV − full prefill | −0.0496 [−0.0886, −0.0130] | −0.0043 [−0.0352, +0.0274] | −0.0140 [−0.0497, +0.0211] |

- **The offset is not specific to InfoFlow KV.** Full prefill, which reuses no cache,
  is also 0.020 to 0.032 above the paper on all three datasets. That does not rescue
  the result: measured against full prefill, InfoFlow KV's MuSiQue score would be
  within 0.03 of the paper's, but its 2WikiMQA score would be 0.035 below it.
- **No recompute is far above the paper**, by 0.07 to 0.17. The released code gives
  each reused chunk its true positions in this arm too. The paper does not say whether
  its own arm did, and this was not tested.

As the rule requires, the run stopped here. NarrativeQA with Qwen3-14B and the
unfinished Qwen3-4B runs, none of which could change the decision, were cancelled on
their nodes. The Qwen3-4B runs with the sink token on 2WikiMQA and HotpotQA had
finished. At the stop the phase had used 5.73 of its 40 GPU-hours, with no capacity
losses.

## Amendment 4: The Stopped Runs Finish (After The Decision, Before They Restart)

The user reviewed the outcome above and decided two things: Phase 2B continues with
`upstream_reproduction` recorded as `not_reproduced`, and the stopped runs finish.
None of them enters the decision, and the outcome does not change.

- **What runs.** NarrativeQA with Qwen3-14B; Qwen3-4B with and without the sink token on
  NarrativeQA and MuSiQue; and Qwen3-4B without it on 2WikiMQA and HotpotQA. The code,
  inputs, and configs are unchanged. The two Qwen3-4B runs that had finished are not
  repeated. The harness cannot resume a run, so the unfinished ones start over.
- **Nodes.** Every run may now have its own `g6e.8xlarge` node, including a dataset's two
  Qwen3-4B runs, which Amendment 2 kept together. They are compared by F1 only; timings
  are still compared only within a run. Up to two clusters may wait for a node at a
  time.
- **Time.** On NarrativeQA the arms that reuse chunks take 26 to 35 s per example, because
  the harness prefills one chunk at a time. Qwen3-14B therefore needs about 7 hours and
  each Qwen3-4B run about 4.5. The remaining runs should take about 19 GPU-hours, for
  about 25 of the phase's 40.

## Amendment 5: Qwen3-4B Runs Queued With The Superseded Patch

The Qwen3-4B jobs of Amendment 4 were first queued from an old job file that named the
patch Amendment 3 had replaced. The first to reach InfoFlow KV's recompute stage failed
there, as Amendment 3 describes, and the other three were cancelled. They saved no
scores and used 1.32 GPU-hours, which count toward the cap. They restart with the
patch `campaign-plan.json` pins, which is their one rerun. Every pinned digest is now
compared with the plan before a job is queued. The Qwen3-14B run is unaffected: it uses
the authors' unpatched code.

## Remaining Results

Every run finished. The evidence record is
[`infoflow-kv-upstream-reproduction.json`](infoflow-kv-upstream-reproduction.json)
(`closed_record_sha256`
`d0ee724af1c6d6e99f792eec0662735aca313cdba238dff54eb7e1f03431a9fc`). It holds each
example's LongBench id, F1, and timings, and no text.
[`verify_infoflow_reproduction.py`](verify_infoflow_reproduction.py) recomputes every mean,
interval, median, and the decision from it:

```bash
python benchmarks/appendix/infoflow-kv-upstream-reproduction/verify_infoflow_reproduction.py
```

### NarrativeQA, Truncated (Qwen3-14B)

Reported only. These runs keep each story's first 32,768 tokens (Amendment 1), so the
comparison with the paper is loose.

| Arm | F1 | Paper |
| --- | ---: | ---: |
| Full prefill | 0.3044 | 0.1654 |
| No recompute | 0.0200 | 0.2078 |
| InfoFlow KV | 0.1513 | 0.2288 |
| CacheBlend | 0.0775 | 0.2197 |

InfoFlow KV − no recompute is +0.1313 [+0.0978, +0.1671], and
InfoFlow KV − full prefill is −0.1531 [−0.1997, −0.1083].
The order of the arms differs from the paper's, where reuse without recomputation beats full
prefill.

### The Harness On Qwen3-4B-Instruct-2507

Reported only. Mean F1; the reuse arms are given with / without the sink token, which full
prefill does not use:

| Arm | 2WikiMQA | HotpotQA | MuSiQue | NarrativeQA, truncated |
| --- | ---: | ---: | ---: | ---: |
| Full prefill | 0.4369 | 0.5608 | 0.2434 | 0.2452 |
| No recompute | 0.1954 / 0.1837 | 0.2655 / 0.2867 | 0.0796 / 0.0864 | 0.0349 / 0.0256 |
| InfoFlow KV | 0.4298 / 0.4125 | 0.4982 / 0.5304 | 0.2272 / 0.2363 | 0.1205 / 0.1220 |
| CacheBlend | 0.3028 / 0.3429 | 0.4140 / 0.5137 | 0.1767 / 0.2060 | 0.1132 / 0.1229 |

Gains over no recompute without the sink token, as in Cachet's Vanilla KV:

| Difference | 2WikiMQA | HotpotQA | MuSiQue | NarrativeQA, truncated |
| --- | ---: | ---: | ---: | ---: |
| InfoFlow KV − no recompute | +0.2288 [+0.1709, +0.2877] | +0.2437 [+0.1812, +0.3078] | +0.1499 [+0.0978, +0.2020] | +0.0965 [+0.0678, +0.1290] |
| CacheBlend − no recompute | +0.1591 [+0.1012, +0.2168] | +0.2270 [+0.1622, +0.2922] | +0.1196 [+0.0714, +0.1714] | +0.0973 [+0.0694, +0.1273] |

Removing the sink token (without − with):

| Arm | 2WikiMQA | HotpotQA | MuSiQue | NarrativeQA, truncated |
| --- | ---: | ---: | ---: | ---: |
| No recompute | −0.0117 [−0.0361, +0.0110] | +0.0212 [+0.0000, +0.0462] | +0.0068 [−0.0007, +0.0160] | −0.0093 [−0.0173, −0.0019] |
| InfoFlow KV | −0.0174 [−0.0519, +0.0156] | +0.0322 [+0.0046, +0.0610] | +0.0091 [−0.0127, +0.0319] | +0.0015 [−0.0126, +0.0160] |
| CacheBlend | +0.0400 [−0.0058, +0.0859] | +0.0997 [+0.0534, +0.1489] | +0.0293 [−0.0103, +0.0707] | +0.0097 [−0.0061, +0.0263] |

- **InfoFlow KV carries over to this model.** It beats no recompute on all four datasets,
  with and without the sink token.
- **The sink token matters little to InfoFlow KV.** Removing it changes F1 by at most 0.032,
  and only HotpotQA's interval excludes 0, in favor of removing it. CacheBlend gains 0.0997
  on HotpotQA without it.

### Timings (Qwen3-14B)

Median time to first token in seconds, as the harness measures it. It prefills the chunks
inside the request, one at a time, so these are not the times of a system that stores them.

| Dataset | Full prefill | No recompute | InfoFlow KV | CacheBlend | InfoFlow KV's scoring / recompute | Tokens recomputed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2WikiMQA | 1.30 | 1.52 | 1.76 | 1.76 | 0.04 / 0.20 | 991 |
| HotpotQA | 3.26 | 2.99 | 3.53 | 3.61 | 0.05 / 0.52 | 2,247 |
| MuSiQue | 3.78 | 3.46 | 4.08 | 4.12 | 0.05 / 0.59 | 2,509 |
| NarrativeQA | 8.04 | 24.32 | 25.82 | 25.96 | 0.06 / 1.46 | 4,690 |

### Cost

The phase used 24.32 of its 40 GPU-hours: 5.73 before the stop, 1.32 on the jobs
queued with the superseded patch (Amendment 5), and 17.27 on the runs that
finished afterwards. There were no capacity losses.
