# Better Quality From InfoFlow KV, Attuner, And KV Packet

Status: **every development score is in; InfoFlow KV's latency curve is left.** What is tried, the rules, and the budget
were fixed here before any GPU job. Results are added below them without changing any of them.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)).

In the [final comparison](../final-method-comparison/) no cache method matched full prefill on
HotpotQA or MuSiQue. Attuner and InfoFlow KV came closest, at 0.369 and 0.364 exact match on
HotpotQA against 0.496 for full prefill and 0.180 for Vanilla KV. This phase tries four changes
and picks the ones that a final run on Quality v2 will test.

## Development Examples

Everything here is chosen on 1,000 HotpotQA and 1,000 MuSiQue questions from the training splits.
They share no id or question with any adapter's training data or with Quality v2's test sets.
**No version tuned here is scored on the test sets in this phase.** The questions are the ones the
faster-loading phase checks its 8-bit payloads on, and the plan pins their SHA-256.

The measure is mean per-example F1 over the 2,000 examples, scored by Quality v2's own scorers.
Exact match is reported beside it. One version **beats** another if the 95% interval of the mean
paired F1 difference lies above 0.

## What Is Tried, In Order

| # | Change | Compared with | Goes to the final run if |
| --- | --- | --- | --- |
| 1 | InfoFlow KV recomputing 25%, 35%, and 50% of the cached tokens | 15%, the published ratio | 15% always goes on. So does the higher ratio with the best F1 among those still faster than full prefill |
| 2 | Attuner trained on documents at local positions | The current adapters, trained at true positions on the same 4,000 examples per dataset | Local beats true |
| 3 | Attuner trained on 16,000 examples per dataset | 4,000, at the better positions of change 2 | 16,000 beats 4,000 |
| 4 | KV Packet retrained on our prompts and Attuner's 4,000 examples per dataset | The authors' adapters | The retrained adapters beat the authors' |

**1. InfoFlow KV's ratio.** All four ratios, Vanilla KV, and full prefill are served on every
development example. The ratios read the same payload files, so they differ only in how much they
recompute. "Faster than full prefill" is judged at 16K tokens with one request at a time and
payloads on local disk: the 95% interval of full prefill's median time to first token over the
method's must lie above 1, over both 16K inputs together. Latency is measured on HotpotQA at 8K, 16K, and 32K tokens and on
MuSiQue at 16K, on the final comparison's inputs. It waits for the faster-loading phase's loader
and the faster-recompute phase's code, because the answer depends on both. F1 does not wait.

**2. Attuner's positions.** The paper trains and reads each document at positions counted from the
document's own start. Our adapters were trained at true positions, which is what Cachet injects by
default. With the authors' code, true positions cost 1.46 F1 on the paper's MuSiQue set. The new
adapters use the same trainer, recipe, examples, teacher answers, and seed; only the documents'
positions change.

**3. Attuner's training data.** 12,000 examples per dataset are added to the first 4,000
([`training_inputs.py`](training_inputs.py)). The recipe stays at one epoch, so four times the data is
also four times the optimizer steps. This tests the two together, not data alone. vLLM writes
the 12,000 new teacher answers by greedy full prefill; the first 4,000 keep theirs. Training starts
only if at most 25% of the new answers hit the 256-token limit, the canary's rule.

**4. KV Packet, retrained.** This is a fair comparison with Attuner: the same examples, prompts, and
teacher answers. The recipe is the authors': 8 header and 8 trailer vectors per document, AdamW at
5e-4 falling linearly to 0, batches of 64, and KL to full prefill's logits. They made 240 updates,
30 passes over 512 examples. We make the same 240 updates, which is 3.84 passes over 4,000. A
timing run of 200 single-example passes comes first, because this training has not been timed here.
It is last, and the first to be dropped if the phase runs over budget.
[`kv_packet_training.py`](kv_packet_training.py) trains on the KV that Cachet serves: on a tiny
Qwen3, its logits match those from Cachet's own per-document KV.

Every ratio, position mode, and adapter has its own configuration digest, so no artifact of one is
ever served as another's.

## Checks On Every Run

- Every cache request must load its payload exactly once, and every InfoFlow KV request must
  recompute its tokens exactly once. Otherwise the run fails, because a request that fell back to
  full prefill would raise a method's score.
- Inputs, scripts, and adapters are copied by SHA-256 and checked. Adapters, teacher answers, and
  rows are copied to the Volume and read back before the next step starts.
- A failed job is rerun once after its cause is found. A second failure stops the phase.

## Results So Far

Development scores of InfoFlow KV's ratios over the 2,000 examples, all served from the same payloads:

| | Full prefill | Vanilla KV | 15% | 25% | 35% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| F1, HotpotQA | 0.755 | 0.312 | 0.583 | 0.644 | 0.682 | 0.717 |
| F1, MuSiQue | 0.270 | 0.043 | 0.172 | 0.210 | 0.237 | 0.258 |
| F1, all | 0.512 | 0.178 | 0.378 | 0.427 | 0.460 | 0.487 |
| Exact match, all | 0.438 | 0.137 | 0.311 | 0.353 | 0.382 | 0.407 |

Every higher ratio beats 15%: by 0.050 [0.037, 0.062], 0.082 [0.068, 0.096], and 0.110 [0.094, 0.126]. None
reaches full prefill; 50% is 0.025 [0.013, 0.037] below it. Which one goes on waits for the latency curve.

**Attuner keeps true positions.** Trained on the same 4,000 examples per dataset, local positions score F1
0.588 on HotpotQA and 0.166 on MuSiQue, against 0.597 and 0.161 at true positions. The difference over
all 2,000 is −0.002 [−0.013, +0.009], so local does not beat true. Change 3 therefore trains at true
positions, and its adapters need no new injection mode.

**Attuner goes on with 16,000 examples per dataset, and KV Packet with the retrained adapters.** Each
beats the version it replaces:

| | HotpotQA F1 | MuSiQue F1 | F1, all | Against the version before |
| --- | ---: | ---: | ---: | ---: |
| Attuner, 4,000 examples | 0.597 | 0.161 | 0.379 | |
| Attuner, 16,000 examples | 0.633 | 0.200 | 0.417 | +0.038 [+0.024, +0.052] |
| KV Packet, the authors' adapters | 0.506 | 0.163 | 0.335 | |
| KV Packet, retrained | 0.557 | 0.152 | 0.354 | +0.020 [+0.005, +0.034] |

- **Attuner gains on both datasets.** Four times the data came with four times the optimizer steps, so
  this does not say which of the two helps.
- **KV Packet gains on HotpotQA only.** MuSiQue's −0.011 [−0.027, +0.004] is not clearly a loss. The rule
  is over both datasets, so both retrained adapters go on.

Three comparisons the plan does not register, for context, over all 2,000 examples:

- **At equal training data Attuner leads KV Packet** by 0.025 [0.008, 0.042]. That is the comparison the
  retraining was for.
- Attuner on 16,000 examples beats InfoFlow KV at 15% by 0.039 [0.019, 0.059], and is about level with it at
  25% (−0.010 [−0.030, +0.009]).
- It is still 0.095 [0.076, 0.114] below full prefill.

## Run Notes

- **AWS had no node** for the first attempt of Attuner's MuSiQue job (2026-12-30). Its 0.28 GPU-hours count.
- **New teacher answers** (2026-12-30): 4 of 12,000 on HotpotQA and none of 12,000 on MuSiQue hit the
  256-token limit, far below the 25% rule.
- **The local-position adapters are scored with a wheel from
  [`cursor/better-quality-with-parity-efc5`](https://github.com/puyuanOT/cachet/tree/cursor/better-quality-with-parity-efc5)**
  at `92f3e9c`: this branch merged with [#589](https://github.com/puyuanOT/cachet/pull/589), which adds the
  injection at local positions and was not on main yet. The evaluation script is the same file.
- **KV Packet's training started before change 3 finished** (2026-12-31), because nodes were free. The
  timing pilots took 0.94 s and 1.41 s per example pass and 23 GB at most, so about 10 GPU-hours for
  both datasets. That put the phase's projection at about 55, under the 60 at which the rest is reviewed.

## Budget

75 GPU-hours at most, 46 expected: 12 for InfoFlow KV, 4 for Attuner's positions, 18 for its data,
and 12 for KV Packet. GPU-hours are node-hours × GPUs per node, including capacity losses. At 60 the
rest is projected, and work stops for approval before the cap would be passed. Everything runs on
on-demand L40S nodes (`g6e.8xlarge`), at most six at once across all phases.

## Files

| File | Holds |
| --- | --- |
| [`campaign-plan.json`](campaign-plan.json) | The rules, recipes, inputs, and budget, for the scripts and the verifier |
| [`development_quality.py`](development_quality.py) | Serves the development examples through Cachet and scores them |
| [`training_inputs.py`](training_inputs.py) | Builds the 16,000-example training sets on CPU |
| [`attuner_training.py`](attuner_training.py) | Trains at local or true positions with the canary's pinned trainer, and writes new teacher answers |
| [`kv_packet_training.py`](kv_packet_training.py) | Trains KV Packet's vectors on Cachet's prompts; the plan pins its SHA-256 |
| [`development_job.py`](development_job.py) | The Databricks job that runs them |
| [`verify_better_quality.py`](verify_better_quality.py) | Recomputes every statistic and decision from the evidence record, `better-quality.json`, which is added with the results. It was written before any score existed |
