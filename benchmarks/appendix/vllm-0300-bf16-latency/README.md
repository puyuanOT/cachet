# Latency With BF16 At Concurrency 1, 2, And 4: Vanilla KV And KV Packet

Status: **complete.** The inputs, cells, jobs, and analysis below were committed
in `b51ff93281ba7ac3d30b62b27b14b3a957070efc` before any GPU run and amended once
during the run, in `8d9819aedd8cfce2a07aa582f705d2125e095923`; the
[results](#results) follow them.

The campaign's [latency tables](../../README.md#main-latency-and-resource-table)
measured Vanilla KV against full prefill at 8K, 16K, and 32K prompts and closed-loop
concurrency 1, 2, and 4, with bitsandbytes 4-bit weights and `fp8_e5m2` KV. This
run measures full prefill, Vanilla KV, and KV Packet in the same layout with BF16
weights and KV, the setting KV Packet's upstream adapters were trained in and its
[publication run](../vllm-0300-bf16-quality-v2/) validated. It decides no
lifecycle field.

## What Runs

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 weights and handoffs |
| Engine | vLLM 0.30.0 with Cachet's connector, in the pinned serving environment |
| Hardware | Databricks AWS `g6.8xlarge` (one NVIDIA L4) per job |
| Harness | Cachet's vLLM release benchmark from a wheel built at the commit that adds this file. A job prepares one dataset's 32 latency examples at one prompt length, generates their handoffs once, then serves full prefill and its cache arm at each of its concurrency levels, each arm and level on a fresh vLLM server (`--release-request-parallelism`) |
| Requests | Per arm and level: one warmup, then 32 examples × 2 repeats interleaved across examples, sent by closed-loop clients at the level's concurrency with zero think time. Quality v2 prompts, greedy decoding, `ignore_eos` with exactly 256 output tokens (`--release-force-output-length`), and a per-request cache salt |
| Loads | `layerwise` with 8 readers, each cache request's payload files evicted from the page cache before it is sent, payload cache off; every cache load is a cold read the provider attests |
| Gate | The release benchmark's publication gate at every level, which also requires every logical prompt to have the target's tokens (`--release-input-tokens-target`) and every response to have 256 tokens |
| KV Packet adapters | Upstream's `packet_wrapper/qwen_3_4b/<dataset>/8_8.pt` at commit `abc8d2c72ef34e9dd4aafacb424f58fdbd72d534`, with the digests and method config digests in the [canary](../kv-packet-vllm-canary/) |

## Inputs

[`build_latency_inputs.py`](build_latency_inputs.py) builds the inputs from the
Quality v2 inputs the publication run used, and
[`campaign-plan.json`](campaign-plan.json) records the sources, the selected
examples, and the outputs by SHA-256:

- For each dataset, the 32 examples with the lowest SHA-256 of
  `cachet.bf16_latency.selection.v1:<dataset>:<example_id>` are used at every
  length; NIAH draws from its 8K grid cells.
- An example's documents become one whitespace-normalized text, cut at word
  boundaries into 4, 8, or 16 consecutive documents for 8K, 16K, and 32K, as the
  campaign tiled its contexts. Each document ends in at least one `" x"` (one
  Qwen3 token) and is padded with more so the logical prompt is exactly 8,192,
  16,384, or 32,768 tokens. Words that do not fit are dropped from the end, which
  only trims NIAH's haystacks at 8K.
- On CPU, after the release benchmark's dataset preparation, all 384 rows have
  exactly their target's tokens, their Vanilla and KV Packet cache segments
  compose to their prompts, and each KV Packet prompt is the logical prompt plus
  16 placeholder slots per document (64, 128, or 256 extra tokens served).

| Dataset | 8,192 tokens | 16,384 tokens | 32,768 tokens |
| --- | --- | --- | --- |
| HotpotQA | `41bcaa56c276af0f32986788fb8854a43266f7fc3e646147e668c5f73f8dcd2c` | `6d0cef71b8de9b2589efed918e731f9c91c75fba0936f40543adac7fe5858dc5` | `540ad173a01f4c75812a19351b49d3c27e49fd5438264f640c9898fc5a1f933c` |
| MuSiQue | `5979cd8c38f0c616fb6e08f90a74d2872a09a753b4f48c31ad71477ef4cb91ad` | `e00b0235e663146e5f913e0dd05a7790cac7995f89983dcfaae681028b81b0bd` | `4269c5920453ed6ec5b3d8d48372759fd3127a929cafd7d82f342e70664f3137` |
| NIAH | `ca37ae204695d3fdff9ff226b2fdc1ca3d26674604c7768b4b3baebc19ed3c49` | `f17248e8321519e80991cbb9e4880ab436b2586adcc2ad7f3df129b8d40eef17` | `f6eb2075731da550d6cf6c2a23cdd2e4314b5303b4aa4ebfb05ab4812e06f32b` |
| Biography | `386bebfe52e71bde3173cbc1ccf083094b3294f59a5fda97e4a70ffaaecc4f29` | `37d4a86c5c45313b0706f4b6609eacc7e1a75b795ccc71befd0f0177c188cb94` | `d998ae37e8e57614b1b78772aa39d62fce58dc70980266cacb5c54bd4ea7e020` |

## Cells

On one L4 at the release benchmark's `--gpu-memory-utilization 0.70`, vLLM's
BF16 KV cache holds 54,656 tokens, and the provider stages each cache request's
payload on the GPU outside that budget (about 4.5 GiB for 32K tokens). Only the
cells whose concurrent requests fit both run; the others would queue or run out
of GPU memory and would measure capacity rather than the methods.

| Prompt | Concurrency 1 | Concurrency 2 | Concurrency 4 |
| --- | --- | --- | --- |
| 8K | Runs | Runs | Runs |
| 16K | Runs | Runs | Not run: 66,600 tokens of KV for four requests |
| 32K | Runs | Not run: 66,000 tokens of KV for two requests | Not run |

## Jobs

24 jobs: Vanilla KV and KV Packet, each on the four datasets at the three
lengths. A job serves its own full prefill, so each cell measures full prefill
twice, once in each method's jobs. Each arm of a cell has 256 measured requests
over four fresh nodes, the size of one campaign deployment block. Three copies
of a job's handoffs need at most 467 GB of the node's local disk (a 32K KV
Packet job).

## Reported

For every cell and arm:

- median and 95th-percentile time to first token (TTFT) and time to completion
  (TTC) of the 256 requests, percentiles linearly interpolated between order
  statistics;
- median decode tokens per second per request
  (`document_kv_cache.benchmark_metrics.request_decode_tokens_per_second`).

Speedups are reference median / treatment median, so values above 1 mean the
treatment is faster:

- Vanilla KV against full prefill from the Vanilla jobs, and KV Packet against
  full prefill from the KV Packet jobs, for TTFT and TTC;
- KV Packet against Vanilla KV, for TTFT and TTC.

Each speedup has a 95% bootstrap interval from 10,000 draws. A draw resamples
the four datasets with replacement and, within each drawn dataset, its 32
examples with replacement, keeping both repeats of an example together; the
compared arms are taken on the same drawn examples (the same job for a method
against its full prefill, the same dataset's two jobs for KV Packet against
Vanilla). The record also reports the cached tokens each load injected and each
job's attempts and cluster-hours.

These numbers are not comparable with the campaign's tables, whose weights,
KV precision, and prompts differ. The run records no GPU or host memory.

## Rules

- A job passes when every level's gate passes, which requires every cache request
  to attest exactly one successful cold `layerwise` load, every logical prompt to
  have the target's tokens, and every response to have 256 tokens.
- Every cell is published whatever it shows.
- The first two jobs are a pilot: KV Packet on HotpotQA at 32K, the largest
  prompts, and at 8K, the highest concurrency. They count toward the run if they
  pass unchanged. If either fails, no other job is submitted until the cause is
  found.
- A job that loses its cluster to AWS capacity is resubmitted. A job that fails
  for any other reason is rerun once with the same inputs; if it fails again, its
  cell is reported from the jobs that passed, with the failure described.

## Budget

Runs reserve cluster-hours under the ledger workload `kv-packet-latency`, capped
at 50. From the publication run's setup, generation, prefill, and decode times,
a job takes about 1.35 hours, so the 24 jobs about 33. If a job would exceed the
cap, the remaining jobs do not run, and this README names them.

## Amendment During The Run (2026-12-14)

The protocol above says every job interleaves its requests across examples, but
the wheel it names (built at `b51ff93281ba7ac3d30b62b27b14b3a957070efc`, SHA-256
`d41d1f05953be5f2754247e733b66fa73ea4902ae62d001f4e3587199e61304d`) interleaved
only runs with more than one concurrency level. The eight 32K jobs run at one
level, so each example's two repeats went out back to back. In four of them (KV
Packet on NIAH; Vanilla on HotpotQA, Biography, and NIAH), one to three cache
requests found 1 to 19 of about 1.18 million payload pages still in the page
cache after eviction, each right after a read of the same payload, so the gate
failed. The other four 32K jobs and all 16 interleaved 8K and 16K jobs passed.

Decided with the user before any rerun: commit
`595c0c6` interleaves single-level runs that repeat examples, and the four
failed jobs run again, once each, from a wheel built at the commit that adds
this amendment. The four 32K jobs that passed are kept with their back-to-back
order, and the record names each job's wheel. Order does not change what a
request measures: every request the record uses passed cold attestation.

Every job's warmup still reads the first example's payload right before that
example's first measured request; none of the 40 such pairs in the interleaved
jobs failed. A rerun that fails again is reported as the rules above say. The
first 24 attempts and one AWS capacity loss used 32.98 cluster-hours; the four
reruns should take about 6.6 more.

## Results

All 24 jobs passed every level's checks: 20 on their first attempt that got a
node, and the four 32K jobs the amendment names on their rerun. The run used
40.22 of its 50 cluster-hours (18.53 for KV Packet, 21.68 for Vanilla),
including the four failed 32K attempts and two clusters lost to AWS capacity.

| File | Contents |
| --- | --- |
| [`bf16-latency.json`](bf16-latency.json) | Both arms' TTFT and TTC for every job, example position, and repeat; each job's wheel, request order, per-level checks, injected tokens, cold-read time, vLLM KV cache size, attempts, and cluster-hours; and every statistic below. `closed_record_sha256` `0ced422bb94ee01a102b2aed2adb49a5a775e786b69c77f45f1c72813005d4ff` |
| [`verify_bf16_latency.py`](verify_bf16_latency.py) | Recomputes every percentile, decode rate, speedup, interval, and job total from the record |

```bash
python benchmarks/appendix/vllm-0300-bf16-latency/verify_bf16_latency.py
```

The record keeps no prompts, documents, answers, or model output.

### Latency And Decode Rate

Each row has 256 requests over four nodes, one per dataset.

| Arm | Prompt | Concurrency | P50 TTFT (s) | P95 TTFT (s) | P50 TTC (s, 256 tokens) | P95 TTC (s, 256 tokens) | P50 decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full prefill (Vanilla jobs) | 8K | 1 | 1.5661 | 1.6058 | 11.1756 | 11.2341 | 26.65 |
| Vanilla&nbsp;KV | 8K | 1 | 0.3513 | 0.3647 | 9.9632 | 9.9851 | 26.62 |
| Full prefill (KV Packet jobs) | 8K | 1 | 1.5635 | 1.6428 | 11.1727 | 11.2763 | 26.64 |
| KV&nbsp;Packet | 8K | 1 | 0.4247 | 0.4422 | 10.0389 | 10.0706 | 26.57 |
| Full prefill (Vanilla jobs) | 8K | 2 | 1.9222 | 2.1692 | 14.1047 | 14.1758 | 21.05 |
| Vanilla&nbsp;KV | 8K | 2 | 0.6473 | 0.6804 | 11.6286 | 11.6609 | 23.30 |
| Full prefill (KV Packet jobs) | 8K | 2 | 1.9701 | 2.2452 | 14.1400 | 14.4012 | 20.95 |
| KV&nbsp;Packet | 8K | 2 | 0.7456 | 0.8418 | 11.7622 | 11.8423 | 23.22 |
| Full prefill (Vanilla jobs) | 8K | 4 | 2.5690 | 2.9623 | 19.6600 | 19.8606 | 14.99 |
| Vanilla&nbsp;KV | 8K | 4 | 1.4053 | 1.4498 | 14.9309 | 14.9686 | 18.94 |
| Full prefill (KV Packet jobs) | 8K | 4 | 2.6337 | 3.1568 | 19.7303 | 20.3496 | 14.94 |
| KV&nbsp;Packet | 8K | 4 | 1.4916 | 1.5732 | 15.0610 | 15.1181 | 18.85 |
| Full prefill (Vanilla jobs) | 16K | 1 | 3.8794 | 3.9741 | 14.7333 | 14.8422 | 23.60 |
| Vanilla&nbsp;KV | 16K | 1 | 0.6698 | 0.7026 | 11.5296 | 11.5748 | 23.57 |
| Full prefill (KV Packet jobs) | 16K | 1 | 3.8820 | 4.0803 | 14.7281 | 14.9665 | 23.60 |
| KV&nbsp;Packet | 16K | 1 | 0.6742 | 0.8461 | 11.5641 | 11.7651 | 23.51 |
| Full prefill (Vanilla jobs) | 16K | 2 | 4.4717 | 4.9316 | 21.2527 | 21.4439 | 15.33 |
| Vanilla&nbsp;KV | 16K | 2 | 1.4549 | 1.4896 | 14.8674 | 14.9154 | 19.10 |
| Full prefill (KV Packet jobs) | 16K | 2 | 4.4940 | 5.0358 | 21.1861 | 21.7020 | 15.29 |
| KV&nbsp;Packet | 16K | 2 | 1.4976 | 1.6216 | 14.9439 | 15.1137 | 19.02 |
| Full prefill (Vanilla jobs) | 32K | 1 | 10.8245 | 11.1474 | 24.1197 | 24.4690 | 19.25 |
| Vanilla&nbsp;KV | 32K | 1 | 1.5511 | 1.5636 | 14.8507 | 14.8980 | 19.25 |
| Full prefill (KV Packet jobs) | 32K | 1 | 10.8397 | 11.1794 | 24.1405 | 24.5085 | 19.25 |
| KV&nbsp;Packet | 32K | 1 | 1.5737 | 1.5885 | 14.9152 | 14.9387 | 19.19 |

### Speedups

Reference median / treatment median, with 95% crossed bootstrap intervals over
the four datasets' nodes and their examples.

| Treatment vs reference | Prompt | Concurrency | TTFT speedup | TTFT 95% CI | TTC speedup | TTC 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla KV vs full prefill | 8K | 1 | 4.4582 | [4.3898, 4.6190] | 1.1217 | [1.1187, 1.1227] |
| Vanilla KV vs full prefill | 8K | 2 | 2.9693 | [2.6156, 3.3397] | 1.2129 | [1.2099, 1.2139] |
| Vanilla KV vs full prefill | 8K | 4 | 1.8281 | [1.7941, 1.8767] | 1.3167 | [1.3131, 1.3221] |
| Vanilla KV vs full prefill | 16K | 1 | 5.7919 | [5.7505, 5.8613] | 1.2779 | [1.2752, 1.2805] |
| Vanilla KV vs full prefill | 16K | 2 | 3.0735 | [2.8701, 3.2891] | 1.4295 | [1.4229, 1.4353] |
| Vanilla KV vs full prefill | 32K | 1 | 6.9788 | [6.9472, 7.0821] | 1.6241 | [1.6211, 1.6364] |
| KV Packet vs full prefill | 8K | 1 | 3.6815 | [3.5747, 4.3900] | 1.1129 | [1.1107, 1.1180] |
| KV Packet vs full prefill | 8K | 2 | 2.6425 | [2.1163, 3.1758] | 1.2022 | [1.1922, 1.2127] |
| KV Packet vs full prefill | 8K | 4 | 1.7657 | [1.6794, 1.8898] | 1.3100 | [1.2990, 1.3327] |
| KV Packet vs full prefill | 16K | 1 | 5.7579 | [4.8557, 5.8197] | 1.2736 | [1.2630, 1.2773] |
| KV Packet vs full prefill | 16K | 2 | 3.0007 | [2.8022, 3.1604] | 1.4177 | [1.4119, 1.4238] |
| KV Packet vs full prefill | 32K | 1 | 6.8880 | [6.7864, 7.0193] | 1.6185 | [1.6087, 1.6330] |
| KV Packet vs Vanilla KV | 8K | 1 | 0.8272 | [0.7812, 0.9875] | 0.9925 | [0.9902, 0.9951] |
| KV Packet vs Vanilla KV | 8K | 2 | 0.8683 | [0.7717, 0.9840] | 0.9886 | [0.9824, 0.9938] |
| KV Packet vs Vanilla KV | 8K | 4 | 0.9421 | [0.9141, 0.9875] | 0.9914 | [0.9891, 0.9945] |
| KV Packet vs Vanilla KV | 16K | 1 | 0.9935 | [0.8214, 1.0012] | 0.9970 | [0.9825, 1.0025] |
| KV Packet vs Vanilla KV | 16K | 2 | 0.9715 | [0.9280, 0.9859] | 0.9949 | [0.9878, 1.0000] |
| KV Packet vs Vanilla KV | 32K | 1 | 0.9856 | [0.9817, 0.9895] | 0.9957 | [0.9939, 0.9980] |

### Reading The Results

- Against full prefill, both cache methods cut median TTFT in every cell: by
  4.46 and 3.68 times (Vanilla, KV Packet) at 8K and concurrency 1, and by 6.98
  and 6.89 times at 32K. Concurrency shrinks the gain as requests wait behind
  each other: Vanilla's 4.46 times at 8K falls to 2.97 at concurrency 2 and 1.83
  at 4.
- TTC improves 1.11 to 1.62 times, because every request decodes 256 tokens.
  At concurrency 1 all arms decode at the same rate; at 2 and 4 the cache arms'
  requests also decode faster (18.94 against 14.99 tokens per second at 8K and
  concurrency 4), since less of the server's time goes to other requests'
  prefill.
- KV Packet's handoffs hold 16 more slots per document (64, 128, and 256 at 8K,
  16K, and 32K), and its median TTFT is 0.7% to 2.9% above Vanilla's at 16K and
  32K. At 8K it is 6% to 21% above, but that gap comes from two KV Packet nodes,
  HotpotQA's and Biography's, whose cold layer reads took about 380 ms against
  about 300 ms on the KV Packet MuSiQue and NIAH nodes for payloads of the same
  size; Vanilla's 8K nodes read in 280 to 300 ms. With four nodes per arm, this
  run cannot separate a method effect at 8K from those nodes' slower reads, and
  the intervals that resample nodes are wide (0.78 to 0.99 at concurrency 1).
  TTC differs from Vanilla's by at most 1.2%.
- vLLM's KV cache held 54,432 tokens in the 8K jobs, which allow four sequences,
  and 54,656 in the others, as the cell table assumed.
- Four of the 32K jobs sent each example's repeats back to back and four were
  interleaved (see the amendment); the record names each job's wheel and order.
- These numbers are not comparable with the campaign's tables, whose weights, KV
  precision, and prompts differ.
