# Final Comparison: Six Ways To Serve Document Prompts On vLLM 0.30.0

Status: **pre-registered; runs pending.** This file fixes the inputs, arms, rules, and
budgets before any run. Results are added below them without changing any of them.

Evidence level: **publication** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)).

This run measures full prefill, Vanilla KV, KV Packet, Attuner, InfoFlow KV, and CacheBlend
in the same way: answer quality on the complete Quality v2 protocol, and latency at 8K,
16K, and 32K tokens. Each earlier canary compared one method with Vanilla KV on at most 200
examples per dataset.

## Arms

| Arm | What it stores | What it serves | What must be said with its results |
| --- | --- | --- | --- |
| Full prefill | Nothing | Base model | The reference |
| Vanilla KV | Each document's KV, computed alone | Base model | |
| KV Packet | Each document wrapped in 8 + 8 trained vectors | Base model | Upstream's adapters, one per dataset, trained on upstream's prompts |
| Attuner | Vanilla KV's bytes | Base model with a merged LoRA | [Our adapters](../attuner-quality-v2-canary/), one per dataset, trained on Quality v2 prompts from the same datasets' training splits |
| InfoFlow KV | Vanilla KV's bytes | Base model; 15% of tokens recomputed per request | No training. `upstream_reproduction` is `not_reproduced`, and its engine validation rests on a condition [changed after its results were seen](../infoflow-kv-vllm-canary/) |
| CacheBlend | Vanilla KV's bytes | Base model; 15% of tokens recomputed per request | No training. Its [live canary](../infoflow-kv-vllm-canary/) failed: it did not beat Vanilla KV |

KV Packet and Attuner are trained and the others are not, and their training data differ, so
a difference between those two is not a difference between the methods alone.

**Attuner does not run the NIAH and Biography quality chunks.** Their prompts have one
document, whose KV Vanilla computes exactly as full prefill does. There is nothing for an
adapter to correct, so none was trained for them.

## Setting

Common to every job: `Qwen/Qwen3-4B-Instruct-2507` at
`cdbee75f17c01a7cc42f958dc650907174af0554` with bfloat16 weights and KV, vLLM 0.30.0 in the
pinned serving environment at 0.70 GPU memory utilization, a Cachet wheel built at the
commit that adds this file, cold `layerwise` loads with 8 readers, and each request's payload
evicted from the page cache before it is sent. Every arm gets a fresh vLLM server and one
warmup request.

[`campaign-plan.json`](campaign-plan.json) lists every job with its input's SHA-256, its
methods in order, and each adapter's and checkpoint's digest.

**One job serves all arms on one node.** Full prefill runs once, and each method's record is
merged with it and gated on its own. Vanilla KV's payload files are generated once, and
Attuner's, InfoFlow KV's, and CacheBlend's handoffs are derived over them: the methods store
the same bytes, and a derived handoff equals the one the method's own generator writes. KV
Packet generates its own payloads after the others' are deleted, or before them.

### Quality

The inputs, 46 chunks, prompts, decoding, parser, and scorers of the
[BF16 Quality v2 run](../vllm-0300-bf16-quality-v2/), on one L4 (`g6.8xlarge`) per job, one
request at a time, up to 256 output tokens: 7,405 HotpotQA, 2,417 MuSiQue, 1,000 NIAH, and
2,000 Biography examples.

### Latency

The 8K, 16K, and 32K inputs of the [BF16 latency run](../vllm-0300-bf16-latency/) for all
four datasets, on one L40S (`g6e.8xlarge`) per job: 32 examples × 2 repeats, interleaved, with
256 forced output tokens.

| Prompt | Concurrency |
| --- | --- |
| 8K, 16K | 1, 2, 4 |
| 32K | 1, 2. Four 32K requests would need about 18 GiB beside vLLM's memory to stage their payloads, more than an L40S leaves |

KV Packet runs first on half of the jobs at each length and last on the others, and the order
of the methods over Vanilla KV's payloads varies between jobs. Answers are not scored, and
these prompts pack several documents for every dataset, so Attuner runs on all of them; NIAH
and Biography use its HotpotQA checkpoint, whose size and speed are the same.

## Questions And Rules

### Quality

1. **Is a method as good as full prefill?** On each of HotpotQA, MuSiQue, and NIAH, a method is
   *non-inferior* if the paired 95% interval of its primary metric minus full prefill's has a
   lower end at or above −0.02, Quality v2's margin. Biography is reported the same way as a
   diagnostic.
2. **Is one method better than another?** For every pair of cache methods on every dataset both
   run, 32 tests in all: the difference with its paired 95% interval, and an exact two-sided
   sign test on the examples where their scores differ. One method is *better* where that
   test's p-value, Holm-adjusted over the 32, is below 0.05. Otherwise no difference is
   claimed.
3. **Do Vanilla KV and KV Packet agree with their earlier full run?** Each one's mean minus its
   sealed BF16 mean, paired by example, is reported per dataset. This is descriptive.

Primary metrics are exact match for HotpotQA and Biography, answer exact match for MuSiQue,
and accuracy for NIAH.

### Latency

For every length and concurrency level, over the length's four jobs:

- each method's median time to first token (TTFT) and time to completion (TTC), and full
  prefill's median over the method's, so values above 1 mean the method is faster. A method is
  *faster* or *slower* than full prefill where the interval lies wholly above or below 1;
- Vanilla KV's median TTFT over each other method's. A method has *no TTFT cost beyond 3%* over
  Vanilla KV if the interval's lower end is at least 0.97, *a cost of more than 3%* if its
  upper end is below 0.97, and is inconclusive otherwise;
- each method's TTFT ratio to Vanilla KV by its position in the job, to show any order effect.

Latency intervals resample the four jobs and, within each, the 32 examples, keeping both
repeats and every method's requests on the same job and examples. All intervals use 10,000
bootstrap draws with seed 20261222.

Every result is published whatever it shows.

### Publication Evidence

`publication_evidence` becomes `passed` for Attuner and for InfoFlow KV if all of these hold
for that method:

1. every quality job that runs it completes and passes its publication gate, with every cache
   request attesting exactly one successful cold load;
2. it and full prefill score every protocol example of each dataset it runs, with no request
   errors;
3. every Attuner load covers its handoff's whole cached prefix; every InfoFlow KV load covers
   every whole block, and every request recomputed its tokens once per load;
4. the evidence record verifies, and InfoFlow KV's Quality v2 report, sealed by
   `quality_v2_report_record`, validates.

A pass says how strong the evidence is, not that the method is useful. Attuner's covers
HotpotQA and MuSiQue only, and the Quality v2 report format needs all four datasets, so
Attuner has the paired record without a sealed report. KV Packet's field already passed.
CacheBlend's cannot pass, because its live canary failed; its full results are published
without it.

## Execution

- **Pilots.** `hotpotqa-00` and `latency-hotpotqa-16k` run first. They count toward the run if
  they pass unchanged. The other jobs of each part start only after its pilot passes, and only
  the pilots' gates, load counts, disk use, and GPU-hours are read before that, not their
  scores or latencies.
- **Stop.** The first job that fails for any reason other than losing its node writes a stop
  marker that keeps every later job from starting ([`comparison_runner.py`](comparison_runner.py)).
  The run resumes only after the cause is understood. That job is rerun once; if it fails
  again, the run stops and the user is asked.
- **Capacity.** At most six on-demand nodes at once, because the AWS account's GPU quota is
  shared. A job that gets no node is retried up to three times, 15 minutes apart. Latency jobs
  also use the team's dedicated L40S node.
- **Budget.** Quality is capped at 180 GPU-hours (workload `final-quality`) and latency at 80
  (`final-latency`), counted from the cluster request to its end for on-demand nodes, lost
  attempts included, and as run time on the dedicated node. About 95 and 25 are expected. If a
  part's projection passes 160 or 70, its remaining jobs wait for the user.

## Differences From The Approved Plan

- Attuner skips the NIAH and Biography quality chunks, since Phase 1B trained no adapter for
  one-document prompts.
- 32K prompts are not run at concurrency 4, for the memory reason above.
- Payloads are shared between the methods that store the same bytes, which roughly halves the
  quality run's cost.
