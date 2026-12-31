# Do Cachet's Methods Match Their Papers' Code?

Status: **complete. KV Packet, InfoFlow KV, and Attuner in Cachet all match their authors'
code.** Everything up to the [results](#results) was fixed before any run and has not changed.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)).

So far the authors' code ran on the authors' benchmarks, and Cachet ran on Quality v2. Here
Cachet serves each paper's own prompts, with the paper's decoding and metric, through its
vLLM path, and is compared example by example with the authors' code. A second part asks why
InfoFlow KV gains less on Quality v2 than in its authors' setup.

## What Is Compared

| | KV Packet | InfoFlow KV | Attuner |
| --- | --- | --- | --- |
| Model | Qwen3-4B-Instruct-2507 | Qwen3-4B-Instruct-2507 | Qwen3-4B |
| Prompts | Upstream's HotpotQA, MuSiQue, NIAH (RULER 8192), and Biography | LongBench 2WikiMQA, HotpotQA, and MuSiQue | The paper's MuSiQue set: supporting paragraphs only |
| Examples | Positions 0 to 499 of each | The 199 scored examples of each | All 2,417 |
| Metric | Upstream's token counts, as per-example F1 | The harness's F1 | Official answer F1 |
| Reference | [Per-example counts](../kv-packet-upstream-complete/) and answers of the authors' code | [Per-example F1](../infoflow-kv-upstream-reproduction/), without the sink token | The authors' code with adapters retrained here |
| Arms in Cachet | Full prefill, KV Packet | Full prefill, Vanilla KV, InfoFlow KV | Full prefill, Vanilla KV, Attuner |

Every arm gets the token ids the authors' code builds for it, and decodes greedily up to
their token limit. Cachet differs from their code only by design: it caches a contiguous
prefix, so text between documents rides on a neighbouring segment, and Vanilla KV and
InfoFlow KV leave the prefix's last partial 16-token block to vLLM.

### Attuner: Retraining On Qwen3-4B

Phase 1A's adapters and teacher answers were lost: its job copied only logs, status, and
scores to the Volume. The user chose to repeat the authors' full recipe. The code, data,
model, and environment are Phase 1A's pins, and the prepared data must equal Phase 1A's file
by file. [`attuner_retrain_job.py`](attuner_retrain_job.py) runs it:

1. **Teacher answers.** The authors' collector, split over four nodes with its own shard
   option and merged by its own code.
2. **Two adapters,** each trained by the authors' trainer: on documents at local positions,
   which is the paper's method, and at true positions, which is what Cachet injects today
   (Phase 1A's patch).
3. **The authors' evaluation** of both on MuSiQue. Full prefill and unadapted reuse do not
   depend on the adapters, so their scores are Phase 1A's.

The retraining is accepted if the local-position adapter's F1 is within 3.0 of the paper's
58.06 and the 95% interval of its difference from unadapted reuse lies above 0, the rule
Phase 1A used. Cachet then serves both adapters. Local positions need a new injection mode,
which this phase adds.

## Pass Rule

For each method, in this order:

1. **Full prefill first.** If Cachet's mean per-example F1 differs from the authors' full
   prefill by more than 0.03 on a dataset, the prompt or decoding is suspect, and the cause
   is found before any score of the method is read.
2. **The method matches** if the 95% interval of the paired difference in per-example F1,
   Cachet minus the authors' code, lies within ±0.05 on every dataset and within ±0.03 over
   all of the method's datasets together. For Attuner this must hold for both adapters.
3. **InfoFlow KV also chooses the same tokens:** over 20 examples per dataset, the median
   share of the authors' chosen tokens that Cachet also chooses is at least 0.9. The 20 are
   evenly spaced over each dataset's 199, and the authors' tokens come from their unmodified
   scorer on the same segments ([`upstream_reference.py`](../infoflow-kv-vllm-canary/upstream_reference.py)).

If a method fails, the authors' code is rerun with Cachet's segment boundaries to find the
difference. It is fixed and checked once more. A second failure stops that method, and the
user is asked before anything is optimized.

**Sample size.** In the [vLLM canary](../infoflow-kv-vllm-canary/) the per-example scores of
Cachet and the authors' code differed with a standard deviation of 0.14, an interval of about
±0.02 on 199 examples. KV Packet's answers reason for up to 512 tokens and may vary more. So
full prefill runs first on 100 HotpotQA and 100 MuSiQue examples. If its spread implies an
interval wider than ±0.025 on 500 examples, KV Packet runs on positions 0 to 999 instead.
This is settled before any KV Packet score is read.

Per-example F1 is used because upstream's pooled F1 moves with single long answers: on
upstream's first 100 NIAH examples two answers that repeat words to the token limit hold 238
of KV Packet's 314 wrong tokens. Pooled F1 is reported beside it.

## Why InfoFlow KV Gains Less On Quality v2

The 199 HotpotQA and 199 MuSiQue questions of the authors' test are also Quality v2
questions. On them InfoFlow KV closes 0.89 and 0.96 of the F1 gap between plain reuse and
full prefill in the authors' setup, and 0.58 and 0.65 in Quality v2's. This part changes one
factor at a time on those questions, with full prefill, Vanilla KV, and InfoFlow KV in Cachet:

| Factor | Change | Compared with |
| --- | --- | --- |
| Metric | Both setups' answers scored both ways, with no new runs | |
| Prompt | Quality v2's question template on the authors' documents, and theirs on ours | The setup whose documents it uses |
| Document size | The authors' documents, each cut to its first 250 tokens | The authors' setup |
| Context length | Our documents among unrelated paragraphs of the same dataset, up to 15,000 tokens | Our setup |
| Tokens recomputed | 2,250 tokens on our prompts instead of 15% (about 400) | Our setup |

[`gap_inputs.py`](gap_inputs.py) builds these prompts. A question template is everything after
the last document, with its answer budget; what precedes the documents stays with them. Every
cell is scored with one token F1 against either setup's accepted answers, after each template's
own parser has taken out the answer. Two limits were known before any run. Cutting the
authors' documents to 250 tokens removes the answer from 8 of the 172 HotpotQA and 40 of the
184 MuSiQue prompts that held it, so short documents are also reported on the prompts that keep
theirs. And the context of `long_context` grows by adding documents, not by lengthening them,
so it also has more of them (about 58 on HotpotQA and 96 on MuSiQue).

A factor is a **cause** if changing it alone moves the closed share, over both datasets
together, by at least 0.15 with a 95% interval that excludes 0. Anything smaller is reported
as unresolved. These are test-set questions. They explain the gap, and nothing is tuned on
them.

## Statistics

Intervals are 95% percentile intervals from 10,000 paired bootstrap resamples of examples,
with seed 20261223. Pooled differences resample within each dataset and weight every example
equally. Every result is published whatever it shows.

## Execution

- **Nodes.** On-demand `g6e.8xlarge` (one L40S), at most six at once. A job that gets no node
  is retried up to three times, 15 minutes apart.
- **Nothing costly stays on a node.** A job succeeds only after every teacher answer, adapter,
  and prediction is on the Volume and has been read back with a matching SHA-256.
- **Stop.** A job that fails for its own reasons leaves a marker that keeps its retries from
  starting. It is rerun once after the cause is found, and a second failure stops the part.
- **Harness.** The code that serves the papers' prompts through Cachet, and the verifier, are
  committed before any Cachet job of this phase.
  [`paper_inputs.py`](paper_inputs.py) builds the prompts with the authors' own code,
  [`serve_paper_prompts.py`](serve_paper_prompts.py) serves them, [`parity_job.py`](parity_job.py)
  runs that on a node, [`score_paper_answers.py`](score_paper_answers.py) scores the answers
  with the authors' own code, and [`verify_paper_parity.py`](verify_paper_parity.py) recomputes
  every statistic and decision. The scorer gives upstream's stored counts on all 12,000 of
  their KV Packet answers.
- **Budget.** The phase is capped at 100 GPU-hours (workload `paper-parity`), counted from
  each cluster request to its end, lost attempts included. The approved plan's 50 did not
  cover the retraining the user chose, which adds about 50. About 76 are expected: 49 for
  Attuner, 8 for KV Packet, 7 for InfoFlow KV, 9 for the gap, and 3 for setup and reruns. If
  the projection passes 80, the user is told, and nothing runs past the cap without the
  user's agreement.

[`campaign-plan.json`](campaign-plan.json) holds these settings and every input's digest.

## Results

**All three methods match their authors' code,** Attuner with both of its adapters. Every
registered condition holds, on the first attempt. Mean per-example F1, with each method's paired difference (Cachet minus the authors'
code) and its 95% interval:

| Method, dataset | Examples | Full prefill, Cachet / authors | Difference | Method, Cachet / authors | Difference [95% interval] |
| --- | ---: | ---: | ---: | ---: | ---: |
| InfoFlow KV, 2WikiMQA | 199 | 0.436 / 0.437 | −0.001 | 0.423 / 0.412 | +0.011 [−0.004, +0.029] |
| InfoFlow KV, HotpotQA | 199 | 0.565 / 0.561 | +0.004 | 0.529 / 0.530 | −0.001 [−0.027, +0.027] |
| InfoFlow KV, MuSiQue | 199 | 0.250 / 0.243 | +0.006 | 0.244 / 0.236 | +0.008 [−0.004, +0.022] |
| InfoFlow KV, all | 597 | | | | +0.006 [−0.005, +0.017] |
| KV Packet, HotpotQA | 500 | 0.384 / 0.382 | +0.002 | 0.350 / 0.353 | −0.003 [−0.025, +0.021] |
| KV Packet, MuSiQue | 500 | 0.218 / 0.203 | +0.015 | 0.118 / 0.107 | +0.010 [−0.006, +0.027] |
| KV Packet, NIAH | 500 | 0.846 / 0.857 | −0.011 | 0.715 / 0.711 | +0.004 [−0.006, +0.015] |
| KV Packet, Biography | 500 | 0.971 / 0.979 | −0.008 | 0.844 / 0.844 | +0.000 [−0.011, +0.011] |
| KV Packet, all | 2,000 | | | | +0.003 [−0.005, +0.011] |
| Attuner, local positions, MuSiQue | 2,417 | 0.614 / 0.610 | +0.004 | 0.597 / 0.586 | +0.011 [−0.000, +0.022] |
| Attuner, true positions, MuSiQue | 2,417 | 0.614 / 0.610 | +0.004 | 0.589 / 0.577 | +0.012 [+0.000, +0.023] |

- The limits were ±0.03 for full prefill, ±0.05 per dataset, and ±0.03 for all datasets.
- InfoFlow KV also chooses the authors' tokens: the median overlap is 0.934 (0.938, 0.924, and
  0.934 by dataset), against the 0.9 required.
- KV Packet's sample stayed at 500 examples. The full-prefill pilot implied intervals of
  ±0.019 on HotpotQA and ±0.024 on MuSiQue, within the ±0.025 limit. No KV Packet score was
  read before full prefill had passed on all four datasets.
- All 1,194 cached loads of InfoFlow KV's runs covered every whole block, and all 2,000 of KV
  Packet's and 4,834 of Attuner's covered their whole prefix.
- Attuner scores slightly higher in Cachet, by less than half of what plain reuse does. That
  was expected [before its scores were read](#attuner-before-any-adapter-score-in-cachet), and
  it is within the margin.

[`paper-parity.json`](paper-parity.json) holds every example's scores on both sides, KV Packet's
token counts, each run's checks, and these statistics. `closed_record_sha256`
`2fb709fb65b0a9ba2ffd79f35de4caf3d0e6c3056e6a82529cfd794b0140d667`. The phase took 59.21
GPU-hours of its 100, 43.06 of them for Attuner's retraining.

```bash
python benchmarks/appendix/paper-parity/verify_paper_parity.py
```

### Why InfoFlow KV Gains Less On Quality v2

**Our prompts hold many small documents, and 15% is too few tokens to repair them.** Each cell
serves the same 398 questions. The closed share is over both datasets, and each change is
against the setup named beside it:

| Cell | Documents (median) | Context tokens | Tokens recomputed | Share closed | Change [95% interval] | Cause by the rule |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Authors' setup | 9 to 10 pages of 580 to 770 tokens | 15,000 to 17,000 | 15% | 0.91 | | |
| Authors' documents, our wording | the same | 15,000 to 17,000 | 15% | 0.96 | +0.06 [−0.08, +0.19] | no |
| Authors' documents cut to 250 tokens | 9 to 10 of 250 | 2,100 to 2,300 | 15%, about 330 | 0.72 | −0.18 [−0.35, −0.02] | yes |
| Our setup | 10 to 20 of 140 to 240 | 2,600 to 3,100 | 15%, about 400 | 0.61 | | |
| Our documents, authors' wording | the same | 2,600 to 3,100 | 15% | 0.53 | −0.08 [−0.19, +0.03] | no |
| Our documents, 2,250 tokens recomputed | the same | 2,600 to 3,100 | 74% to 83% | 1.03 | +0.42 [+0.32, +0.53] | yes |
| Our documents among others, 15,000 tokens | 58 to 96 of 140 to 230 | 15,000 | 15%, about 2,250 | 0.43 | −0.18 [−0.30, −0.06] | yes, but in the other direction |

- **The metric and the wording are not causes.** Either setup's metric gives the same share, to
  within 0.002, on either setup's answers.
- **A longer context does not help.** Lengthening ours by adding documents lowers the share, so
  the authors' longer prompts do not explain their larger gain.
- **Neither does the number of tokens recomputed.** The last cell recomputes as many as the
  authors' setup does and closes less than half as much.
- **What is left is the documents.** One comparison was not registered and was made after seeing
  the results: the second and last cells share their wording, length, and tokens recomputed,
  and differ only in the documents. Few large pages close 0.96 and many small ones 0.43, a
  difference of −0.53 [−0.66, −0.41]. It does not separate the documents' size from their
  number.
- **Recomputing more of our prompts repairs them,** but the cell that shows it recomputes most of
  the prompt, which is close to full prefill. How much is enough is a question for ratios
  between 15% and 50%.
- **Plain reuse breaks down with many small documents.** In the last cell Vanilla KV gave an
  answer in the required form on 4 of 398 prompts, and InfoFlow KV on 393. All 796 loads
  succeeded.
- **Cutting documents also removed some answers** (8 HotpotQA and 40 MuSiQue prompts). On the
  prompts that kept theirs the change is the same size, −0.20.

### Attuner: The Retraining Is Accepted

With the authors' trainer, evaluation, and full recipe on Qwen3-4B, answer F1 (in points) on the
paper's 2,417 MuSiQue questions:

| Adapter | Here | Phase 1A | Paper | Minus unadapted reuse [95% interval] |
| --- | ---: | ---: | ---: | ---: |
| Local positions, the paper's method | 58.60 | 59.22 | 58.06 | +9.9 [+8.2, +11.5] |
| True positions, Cachet's default | 57.74 | 57.76 | | +9.0 [+7.4, +10.6] |

The rule holds: the local adapter is 0.54 from the paper, within 3.0, and its interval over
unadapted reuse lies above 0. Both adapters are on the Volume with matching SHA-256.

### Attuner: Before Any Adapter Score In Cachet

- All 12,000 teacher answers were collected again, 4,000 per dataset, and are on the Volume.
- **Full prefill matches:** Cachet's answer F1 on the 2,417 questions is 0.614, the authors' 0.610, a
  difference of +0.004 [−0.003, +0.011].
- **Plain reuse scores higher in Cachet** by 0.028 [0.017, 0.040]. This is not a registered check.
  The authors' plain reuse starts every document at position 0, and against their true-position
  variant the difference is still 0.022 [0.011, 0.033]. The likely rest is a design
  difference: Cachet stores the text before the first document with it, so that document's KV
  is exact, while the authors compute every document alone. With two to four documents per
  question that repairs a large share of them. It could move Attuner's comparison in the same
  direction, and was written down before any adapter score was read.
