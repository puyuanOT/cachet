# Latency With BF16 At Concurrency 1, 2, And 4: Vanilla KV And KV Packet

Status: **pre-registered; runs pending.** This file fixes the inputs, the cells,
the jobs, and the analysis before any GPU run. Results are added below them
without changing any of them.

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
