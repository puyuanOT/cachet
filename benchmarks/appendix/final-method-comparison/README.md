# Final Comparison: Six Ways To Serve Document Prompts On vLLM 0.30.0

Status: **complete ([summary](#summary-of-results)).** Everything up to the results was fixed
before any run and has not changed.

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

## Summary Of Results

|  | Full prefill | Vanilla KV | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HotpotQA exact match | 0.496 | 0.180 | 0.317 | 0.369 | 0.364 | 0.232 |
| MuSiQue answer exact match | 0.184 | 0.012 | 0.088 | 0.086 | 0.097 | 0.031 |
| Share of Vanilla KV's gap to full prefill closed, HotpotQA / MuSiQue |  |  | 43% / 44% | 60% / 43% | 58% / 49% | 16% / 11% |
| Median TTFT at 16K, one request at a time (s) | 1.15 | 0.66 | 0.67 | 0.66 | 1.11 | 1.09 |
| Median TTFT at 32K, one request at a time (s) | 3.19 | 1.54 | 1.56 | 1.55 | 2.71 | 2.71 |
| Needs trained weights | no | no | yes | yes | no | no |

- **No cache method matches full prefill on questions that span several documents.** None is
  non-inferior on HotpotQA or MuSiQue. All four that ran NIAH are non-inferior there.
- **Attuner, InfoFlow KV, and KV Packet each recover about half of what Vanilla KV loses.** On
  HotpotQA Attuner and InfoFlow KV are both better than KV Packet, and no difference between
  the two is claimed. On MuSiQue no difference among the three is claimed.
- **Attuner is the only method at Vanilla KV's speed that no other cache method beats on
  either dataset.** It needs a LoRA trained for the workload and a second set of served weights.
- **InfoFlow KV needs no training and scores about as well as Attuner, but gives back most of
  the time saved.** Its median TTFT is 1.3 to 1.8 times Vanilla KV's.
- **CacheBlend costs about as much as InfoFlow KV and recovers far less.**

## Quality Results

All 46 jobs passed on their first attempt, with no request errors. Mean primary scores:

| Dataset (metric) | Full prefill | Vanilla KV | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HotpotQA (exact match) | 0.496 | 0.180 | 0.317 | 0.369 | 0.364 | 0.232 |
| MuSiQue (answer exact match) | 0.184 | 0.012 | 0.088 | 0.086 | 0.097 | 0.031 |
| NIAH (accuracy) | 0.986 | 0.988 | 1.000 | not run | 0.988 | 0.989 |
| Biography (exact match) | 0.078 | 0.078 | 0.093 | not run | 0.078 | 0.078 |

**Against full prefill.** Each method's mean minus full prefill's, its paired 95% interval, and
whether it is non-inferior (lower end at or above −0.02). Biography is a diagnostic:

| Dataset | Vanilla KV | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | ---: | ---: | ---: | ---: | ---: |
| HotpotQA | −0.317 [−0.329, −0.305], no | −0.180 [−0.191, −0.168], no | −0.127 [−0.139, −0.116], no | −0.133 [−0.143, −0.123], no | −0.264 [−0.276, −0.253], no |
| MuSiQue | −0.172 [−0.188, −0.156], no | −0.096 [−0.111, −0.081], no | −0.098 [−0.114, −0.081], no | −0.087 [−0.102, −0.072], no | −0.153 [−0.168, −0.137], no |
| NIAH | +0.002 [−0.003, +0.007], yes | +0.014 [+0.007, +0.022], yes | not run | +0.002 [−0.003, +0.007], yes | +0.003 [−0.001, +0.008], yes |
| Biography | −0.001 [−0.003, +0.001] | +0.015 [+0.008, +0.022] | not run | +0.000 [−0.002, +0.002] | +0.000 [−0.002, +0.002] |

**Between methods.** All 32 registered tests:

<details>
<summary>Every pair</summary>

| Dataset | Pair | Difference, 95% CI | Wins / losses | Holm-adjusted p | Better |
| --- | --- | ---: | ---: | ---: | ---: |
| HotpotQA | Vanilla KV − KV Packet | −0.137 [−0.147, −0.127] | 291 / 1305 | 1.1e-151 | KV Packet |
| HotpotQA | Vanilla KV − Attuner | −0.189 [−0.200, −0.178] | 252 / 1654 | 7.1e-251 | Attuner |
| HotpotQA | Vanilla KV − InfoFlow KV | −0.184 [−0.195, −0.173] | 302 / 1664 | 4.7e-226 | InfoFlow KV |
| HotpotQA | Vanilla KV − CacheBlend | −0.052 [−0.062, −0.043] | 505 / 891 | 7.4e-24 | CacheBlend |
| HotpotQA | KV Packet − Attuner | −0.052 [−0.063, −0.042] | 568 / 956 | 4.5e-22 | Attuner |
| HotpotQA | KV Packet − InfoFlow KV | −0.047 [−0.058, −0.036] | 649 / 997 | 1.6e-16 | InfoFlow KV |
| HotpotQA | KV Packet − CacheBlend | +0.085 [+0.074, +0.095] | 1129 / 501 | 2.5e-54 | KV Packet |
| HotpotQA | Attuner − InfoFlow KV | +0.005 [−0.006, +0.017] | 898 / 858 | 1 | no difference claimed |
| HotpotQA | Attuner − CacheBlend | +0.137 [+0.126, +0.148] | 1451 / 435 | 7.0e-126 | Attuner |
| HotpotQA | InfoFlow KV − CacheBlend | +0.132 [+0.122, +0.142] | 1250 / 274 | 2.1e-147 | InfoFlow KV |
| MuSiQue | Vanilla KV − KV Packet | −0.076 [−0.088, −0.065] | 14 / 198 | 2.1e-41 | KV Packet |
| MuSiQue | Vanilla KV − Attuner | −0.074 [−0.086, −0.064] | 12 / 192 | 1.6e-41 | Attuner |
| MuSiQue | Vanilla KV − InfoFlow KV | −0.085 [−0.097, −0.073] | 18 / 223 | 9.8e-45 | InfoFlow KV |
| MuSiQue | Vanilla KV − CacheBlend | −0.019 [−0.027, −0.012] | 23 / 70 | 1.9e-05 | CacheBlend |
| MuSiQue | KV Packet − Attuner | +0.002 [−0.010, +0.014] | 109 / 105 | 1 | no difference claimed |
| MuSiQue | KV Packet − InfoFlow KV | −0.009 [−0.021, +0.004] | 109 / 130 | 1 | no difference claimed |
| MuSiQue | KV Packet − CacheBlend | +0.057 [+0.045, +0.068] | 177 / 40 | 1.8e-20 | KV Packet |
| MuSiQue | Attuner − InfoFlow KV | −0.010 [−0.024, +0.003] | 129 / 154 | 1 | no difference claimed |
| MuSiQue | Attuner − CacheBlend | +0.055 [+0.044, +0.066] | 169 / 36 | 1.7e-20 | Attuner |
| MuSiQue | InfoFlow KV − CacheBlend | +0.065 [+0.054, +0.077] | 185 / 27 | 8.6e-29 | InfoFlow KV |
| NIAH | Vanilla KV − KV Packet | −0.012 [−0.019, −0.006] | 0 / 12 | 0.006 | KV Packet |
| NIAH | Vanilla KV − InfoFlow KV | +0.000 [+0.000, +0.000] | 0 / 0 | 1 | no difference claimed |
| NIAH | Vanilla KV − CacheBlend | −0.001 [−0.005, +0.002] | 1 / 2 | 1 | no difference claimed |
| NIAH | KV Packet − InfoFlow KV | +0.012 [+0.006, +0.019] | 12 / 0 | 0.006 | KV Packet |
| NIAH | KV Packet − CacheBlend | +0.011 [+0.005, +0.018] | 11 / 0 | 0.011 | KV Packet |
| NIAH | InfoFlow KV − CacheBlend | −0.001 [−0.005, +0.002] | 1 / 2 | 1 | no difference claimed |
| Biography | Vanilla KV − KV Packet | −0.015 [−0.023, −0.008] | 12 / 42 | 8.3e-04 | KV Packet |
| Biography | Vanilla KV − InfoFlow KV | −0.001 [−0.002, +0.000] | 0 / 1 | 1 | no difference claimed |
| Biography | Vanilla KV − CacheBlend | −0.001 [−0.002, +0.000] | 0 / 1 | 1 | no difference claimed |
| Biography | KV Packet − InfoFlow KV | +0.015 [+0.008, +0.022] | 41 / 12 | 0.001 | KV Packet |
| Biography | KV Packet − CacheBlend | +0.015 [+0.008, +0.022] | 41 / 12 | 0.001 | KV Packet |
| Biography | InfoFlow KV − CacheBlend | +0.000 [+0.000, +0.000] | 0 / 0 | 1 | no difference claimed |

</details>

Read these with the scores:

- **CacheBlend is better than Vanilla KV here on HotpotQA and MuSiQue, although its canary
  failed.** The canary's 200 examples per dataset could not resolve gains of 0.052 and 0.019.
  Its `live_canary` stays `failed`, as that run's rule decided.
- **InfoFlow KV is Vanilla KV on NIAH and Biography.** It never recomputes the first document,
  whose KV is already exact, so it recomputed no tokens on these one-document prompts. Its
  text equaled Vanilla KV's on all 1,000 NIAH examples.
- **NIAH differences are about format, not retrieval.** Every miss, in every arm, has the
  correct number written inside a sentence, which the exact-value scorer rejects. KV Packet
  answered all 1,000 with the bare number.
- **Attuner and KV Packet were trained on different data.** Attuner saw Quality v2 prompts, so
  its HotpotQA lead over KV Packet is not a difference between the methods alone.

This run agrees with the [earlier BF16 run](../vllm-0300-bf16-quality-v2/) on the arms both
served. This run's mean minus the earlier one's, and how many examples changed score:

| Dataset | Full prefill | Vanilla KV | KV Packet |
| --- | ---: | ---: | ---: |
| HotpotQA | +0.0005 (34) | +0.0008 (34) | +0.0004 (29) |
| MuSiQue | −0.0004 (11) | +0.0000 (6) | +0.0000 (4) |
| NIAH | +0.0000 (2) | −0.0010 (3) | +0.0000 (0) |
| Biography | +0.0005 (1) | −0.0005 (1) | −0.0005 (1) |

Median TTFT in seconds on the quality jobs' L4, one request at a time. HotpotQA and MuSiQue
prompts have about 2,600 and 3,100 cached tokens. These are descriptive; the registered
latency rules use the L40S run below:

| Dataset | Full prefill | Vanilla KV | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HotpotQA | 0.48 | 0.15 | 0.16 | 0.15 | 0.35 | 0.32 |
| MuSiQue | 0.58 | 0.18 | 0.19 | 0.17 | 0.41 | 0.38 |
| NIAH | 3.87 | 0.71 | 0.70 | not run | 0.73 | 2.19 |
| Biography | 0.10 | 0.09 | 0.09 | not run | 0.10 | 0.16 |

[`quality.json`](quality.json) holds every example's score and timings in each arm, each job's
checks, and these statistics. `closed_record_sha256` `c62940eff9f6615c95063989612347c63d8a16fc0c4a3ac6dba2e55854c6e098`. The jobs
took 96.24 GPU-hours.

### Publication Evidence

`publication_evidence` is **passed** for Attuner, on HotpotQA and MuSiQue, and for InfoFlow
KV, on all four datasets: every registered condition holds. InfoFlow KV's sealed
[Quality v2 report](quality-v2-report-infoflow-kv.json) is rendered in the
[benchmark root](../../README.md#infoflow-kvs-sealed-report). A pass describes the evidence, not
the method. InfoFlow KV's `upstream_reproduction` is still `not_reproduced`, and its
`engine_validation` still rests on a condition changed after its results were seen.

## Latency Results

All 12 jobs passed on their first attempt, and every rule below is the registered one.

- **With one request at a time, Vanilla KV, KV Packet, and Attuner are faster than full
  prefill:** median TTFT is about 1.4 times faster at 8K, 1.7 times at 16K, and 2.1 times
  at 32K.
- **KV Packet and Attuner have no TTFT cost beyond 3% over Vanilla KV** at any length or
  concurrency level. KV Packet's is 0.9% to 1.4% and Attuner's at most 0.4%.
- **InfoFlow KV and CacheBlend give back most of that gain.** Both cost more than 3% over
  Vanilla KV everywhere: their median TTFT is 1.3 to 1.8 times Vanilla KV's. Alone, they are
  slower than full prefill at 8K, 3% to 5% faster at 16K, and 18% faster at 32K. Recomputing
  15% of the tokens took a median 0.42 s (InfoFlow KV) and 0.40 s (CacheBlend) at 16K, and
  1.11 s for both at 32K.
- **Under concurrency no cache method is shown to improve median TTFT.** At concurrency 2 Vanilla KV, KV
  Packet, and Attuner are inconclusive against full prefill, and at concurrency 4 every cache
  method is slower: Vanilla KV's median TTFT is 1.8 times full prefill's at 8K and 2.1 times at 16K.
  Cold loads share one local disk. A 16K load took a median 0.58 s alone and 3.07 s at
  concurrency 4.
- **Whole responses of 256 tokens still finish sooner** with Vanilla KV, KV Packet, and
  Attuner at every length and level, by 3% to 26%. InfoFlow KV and CacheBlend are slower
  than full prefill at 8K and at 16K with concurrency 4, and 1% to 9% faster elsewhere.

These are cold loads: each payload is evicted from the page cache before its request. A
service that keeps payloads in memory avoids the shared disk; see
[resident payloads](../vllm-0300-l40s-resident-payloads/). The concurrency results repeat the
[earlier L40S run](../vllm-0300-bf16-latency-l40s/), where Vanilla KV's ratio at 16K and
concurrency 4 was 0.470, against 0.480 here.

Median TTFT in seconds, over 256 requests per arm:

| Prompt | Concurrency | Full prefill | Vanilla KV | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 8K | 1 | 0.46 | 0.33 | 0.34 | 0.33 | 0.54 | 0.51 |
| 8K | 2 | 0.65 | 0.64 | 0.64 | 0.64 | 1.04 | 0.99 |
| 8K | 4 | 0.82 | 1.43 | 1.45 | 1.43 | 2.00 | 1.92 |
| 16K | 1 | 1.15 | 0.66 | 0.67 | 0.66 | 1.11 | 1.09 |
| 16K | 2 | 1.43 | 1.48 | 1.50 | 1.48 | 2.18 | 2.14 |
| 16K | 4 | 1.85 | 3.86 | 3.90 | 3.87 | 5.17 | 5.11 |
| 32K | 1 | 3.19 | 1.54 | 1.56 | 1.55 | 2.71 | 2.71 |
| 32K | 2 | 3.89 | 3.93 | 3.97 | 3.93 | 5.33 | 5.34 |

Full prefill's median TTFT over each method's, with 95% intervals. Above 1 is faster:

| Prompt | Concurrency | Vanilla KV | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 1 | 1.39 [1.34, 1.40] | 1.38 [1.32, 1.39] | 1.39 [1.34, 1.40] | 0.86 [0.84, 0.87] | 0.91 [0.89, 0.92] |
| 8K | 2 | 1.02 [0.90, 1.29] | 1.01 [0.89, 1.28] | 1.02 [0.89, 1.29] | 0.63 [0.55, 0.79] | 0.66 [0.58, 0.83] |
| 8K | 4 | 0.57 [0.52, 0.62] | 0.56 [0.52, 0.61] | 0.57 [0.52, 0.62] | 0.41 [0.37, 0.44] | 0.43 [0.39, 0.46] |
| 16K | 1 | 1.74 [1.71, 1.82] | 1.71 [1.68, 1.82] | 1.74 [1.72, 1.81] | 1.03 [1.02, 1.06] | 1.05 [1.04, 1.08] |
| 16K | 2 | 0.97 [0.89, 1.17] | 0.95 [0.88, 1.15] | 0.97 [0.89, 1.17] | 0.65 [0.60, 0.80] | 0.67 [0.61, 0.82] |
| 16K | 4 | 0.48 [0.47, 0.49] | 0.48 [0.47, 0.48] | 0.48 [0.47, 0.48] | 0.36 [0.35, 0.36] | 0.36 [0.36, 0.37] |
| 32K | 1 | 2.06 [2.04, 2.10] | 2.04 [2.01, 2.07] | 2.06 [2.04, 2.10] | 1.18 [1.17, 1.20] | 1.18 [1.17, 1.20] |
| 32K | 2 | 0.99 [0.91, 1.13] | 0.98 [0.90, 1.12] | 0.99 [0.91, 1.13] | 0.73 [0.67, 0.84] | 0.73 [0.67, 0.84] |

The same for time to completion:

| Prompt | Concurrency | Vanilla KV | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 1 | 1.03 [1.03, 1.03] | 1.03 [1.03, 1.03] | 1.03 [1.03, 1.04] | 0.98 [0.98, 0.98] | 0.99 [0.99, 0.99] |
| 8K | 2 | 1.05 [1.05, 1.06] | 1.05 [1.05, 1.05] | 1.05 [1.05, 1.06] | 0.97 [0.97, 0.97] | 0.98 [0.98, 0.98] |
| 8K | 4 | 1.05 [1.04, 1.05] | 1.04 [1.04, 1.05] | 1.05 [1.04, 1.05] | 0.96 [0.96, 0.96] | 0.97 [0.97, 0.97] |
| 16K | 1 | 1.11 [1.10, 1.11] | 1.10 [1.10, 1.11] | 1.10 [1.10, 1.11] | 1.01 [1.01, 1.01] | 1.01 [1.01, 1.02] |
| 16K | 2 | 1.12 [1.12, 1.13] | 1.12 [1.12, 1.12] | 1.12 [1.12, 1.12] | 1.01 [1.01, 1.02] | 1.02 [1.01, 1.03] |
| 16K | 4 | 1.05 [1.05, 1.06] | 1.05 [1.05, 1.05] | 1.05 [1.05, 1.05] | 0.94 [0.93, 0.94] | 0.94 [0.94, 0.94] |
| 32K | 1 | 1.26 [1.25, 1.27] | 1.25 [1.25, 1.26] | 1.26 [1.25, 1.27] | 1.06 [1.06, 1.07] | 1.06 [1.06, 1.07] |
| 32K | 2 | 1.23 [1.22, 1.24] | 1.22 [1.22, 1.23] | 1.23 [1.22, 1.24] | 1.09 [1.08, 1.09] | 1.08 [1.08, 1.09] |

Vanilla KV's median TTFT over each other method's. An interval at or above 0.97 means no cost
beyond 3%:

| Prompt | Concurrency | KV Packet | Attuner | InfoFlow KV | CacheBlend |
| --- | --- | ---: | ---: | ---: | ---: |
| 8K | 1 | 0.991 [0.984, 0.994] | 0.999 [0.987, 1.003] | 0.621 [0.616, 0.630] | 0.655 [0.652, 0.667] |
| 8K | 2 | 0.988 [0.982, 0.995] | 0.996 [0.989, 1.001] | 0.613 [0.608, 0.621] | 0.647 [0.643, 0.657] |
| 8K | 4 | 0.987 [0.984, 0.989] | 0.999 [0.997, 1.001] | 0.716 [0.715, 0.721] | 0.745 [0.744, 0.747] |
| 16K | 1 | 0.986 [0.979, 1.002] | 1.001 [0.995, 1.007] | 0.593 [0.581, 0.598] | 0.606 [0.593, 0.611] |
| 16K | 2 | 0.986 [0.985, 0.988] | 1.000 [0.998, 1.003] | 0.678 [0.673, 0.703] | 0.691 [0.685, 0.716] |
| 16K | 4 | 0.990 [0.989, 0.991] | 0.999 [0.998, 0.999] | 0.748 [0.747, 0.749] | 0.756 [0.755, 0.758] |
| 32K | 1 | 0.987 [0.983, 0.989] | 0.998 [0.995, 0.999] | 0.570 [0.567, 0.578] | 0.570 [0.566, 0.580] |
| 32K | 2 | 0.991 [0.988, 0.992] | 0.999 [0.997, 1.000] | 0.737 [0.734, 0.751] | 0.736 [0.733, 0.753] |

A method's place in its job made no visible difference: KV Packet's median TTFT ratio to
Vanilla KV was 1.012 running first and 1.013 running last.

[`latency.json`](latency.json) holds every request's timings, each pass's checks, and these
statistics. `closed_record_sha256` `7fb4ac095894c910c90f92c1caa6a61e472df3a9b214e561e52ea213e00a5766`. The jobs took
26.38 GPU-hours.
