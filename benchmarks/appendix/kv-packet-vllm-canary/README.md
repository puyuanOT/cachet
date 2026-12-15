# KV Packet vLLM Canary (Qwen3-4B)

Status: **complete; `engine_validation` and `live_canary` passed.** The
protocol and decision rules below were committed in
`dbff5aebc635975a1512aa7fc0bf588af119a4aa` before any GPU run and are
unchanged; the [results](#results) follow them.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)). The
[Transformers canary](../kv-packet-quality-v2-canary/) showed upstream's
adapters beating Vanilla KV under Quality v2 prompts, and
[`docs/kv-packet.md`](../../../docs/kv-packet.md) then added KV Packet's vLLM
serving path. This canary runs that path on vLLM for the first time. It covers
steps 6 to 8 of the
[OpenTable GPU escalation path](../../../docs/adding-a-kv-method.md#opentable-gpu-escalation-path):
engine validation on Databricks, then paired runs of baseline prefill, Vanilla
KV, and Cachet's KV Packet integration, with the Transformers canary's KV Packet
arm as the upstream reference. It decides KV Packet's `engine_validation` and
`live_canary` lifecycle fields.

## What Runs

Every job is Cachet's vLLM release benchmark (`cachet-vllm-smoke` through
`document_kv_cache.databricks_vllm_smoke_job`), from a Cachet wheel built at the
commit that adds this file. A job prepares one dataset, generates its handoffs
on the node, and serves baseline prefill and one cache arm, each from a fresh
vLLM server, one request at a time, after one warmup request per arm. Every
cache load is a cold read from local disk that the provider attests, and the
run fails if the release benchmark's publication gate does not pass.

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 weights and handoffs |
| Engine | vLLM 0.30.0 with Cachet's connector, in the pinned serving environment (torch 2.13.0+cu129, transformers 5.12.1) |
| Hardware | Databricks AWS `g6.8xlarge` (one NVIDIA L4), the release target |
| Data | The staged Quality v2 inputs the Transformers canary used: its first 200 HotpotQA, MuSiQue, and Biography examples and its first 54 NIAH examples, six per length and depth cell. SHA-256: `biography.jsonl` `8996bd76ed7b86c0f82a6eccdedaef1e37c5f2bcdbe359c787feb1dea9f03168`, `hotpotqa.jsonl` `c871d8536c48e8db5e39e2215ae5e9eb37260dbc4eb871816e2049f1863ae2dc`, `musique.jsonl` `f1404c3ccef4b1df8954525efc95f09ce26e4cbf39747372c06f452fd9d13c6a`, `niah.jsonl` `d6c2c9d988e1417c1434cc565602a4b2c4334f87808e96e7eed98caad69f2c39` |
| Prompt, decoding, scoring | Quality v2: one Qwen3 chat user turn, greedy decoding up to 256 tokens, the shared `<final_answer>` parser, and each dataset's primary metric (exact match for Biography and HotpotQA, `answer_em` for MuSiQue, accuracy for NIAH) |
| Loads | The release configuration: `layerwise` with 8 readers, each cache request's payload files evicted from the page cache before it is sent, payload cache off |
| KV Packet adapters | Upstream's `packet_wrapper/qwen_3_4b/<dataset>/8_8.pt` at commit `abc8d2c72ef34e9dd4aafacb424f58fdbd72d534`, one per dataset as in the Transformers canary, with placeholder `<\|fim_pad\|>` (token 151662) |

| Dataset | Adapter digest (`kv_packet_adapter_digest`) | Method config digest |
| --- | --- | --- |
| HotpotQA | `a79bbe7495f71f732b96a40bac0930c219d4fbe36f886e0aeac345e0cb719917` | `c7259765ee4bb83587554a7e3be48147f2ef33486ee966dd7786bf5e66d18969` |
| MuSiQue | `a252fd402313decd990e1784dbe2edcb5e38d3c2195f08e4d0583eb14b58c8d1` | `83ada7933321060c8a2456eef3693feb08d618c5153b12afd1d511c808c04b19` |
| Biography | `0570a9f5ae7c7df248c24484c894b04febdec9027727242355a50a54af5f6584` | `c65e8308e1782b879c005cb76491910916621aa767d2c9f82398628a36d01ca6` |
| NIAH | `0234fbbc9733291b028ff2e7ec393619a3e325a9bd765a4cafb41f98d10a7283` | `fd237d919a4f44426003bedab461dc30d3fd2ee917852044eb0ea00ed8caf664` |

On CPU, with the pinned tokenizer, every one of the 654 examples passed handoff
generation's composition check for KV Packet's segments, and each served prompt's
tokens without the placeholder are exactly its logical prompt's, 16 more per
document.

### Jobs

| Phase | Jobs | Examples | Cache arm | Loads |
| --- | --- | --- | --- | --- |
| Smoke | `smoke-layerwise`, `smoke-serial` | HotpotQA, first 20 | KV Packet | `layerwise`, then `serial` |
| Paired | `vanilla-hotpotqa`, `kv-packet-hotpotqa` | HotpotQA, first 200 | Vanilla, KV Packet | `layerwise` |
| Paired | `vanilla-musique`, `kv-packet-musique` | MuSiQue, first 200 | Vanilla, KV Packet | `layerwise` |
| Paired | `vanilla-biography`, `kv-packet-biography` | Biography, first 200 | Vanilla, KV Packet | `layerwise` |
| Paired | `vanilla-niah`, `kv-packet-niah` | NIAH, first 54 | Vanilla, KV Packet | `layerwise` |

Each job also runs baseline prefill on its examples, so every cache arm has a
baseline from its own node. The paired jobs start only after both smoke jobs
complete. One dataset per job keeps each job to one upstream adapter and keeps
its handoffs, stored three times for `layerwise` loads, within the node's
local disk.

## Decision Rules

### Engine Validation

`engine_validation` becomes `passed` if all three hold:

1. Every KV Packet job (both smoke jobs and the four paired KV Packet jobs)
   completes and passes the release benchmark's publication gate: arms
   isolated, and every cache request attests exactly one successful cold load.
2. Every KV Packet load, warmup or measured, covers its handoff's whole cached
   prefix: its provider telemetry has `source_token_start` 0 and
   `source_token_end` equal to `handoff_total_tokens`, so no adapter slot is left
   for vLLM to compute.
3. In the smoke jobs, every KV Packet request returns the same text with
   `layerwise` and `serial` loads.

### Live Canary

Evaluated only if engine validation passes. `live_canary` becomes `passed` if
both hold on HotpotQA and on MuSiQue:

1. **KV Packet beats Vanilla in vLLM:** the 95% interval of
   mean(KV Packet − Vanilla) of the primary metric lies above zero.
2. **KV Packet in vLLM is comparable with the Transformers reference:** the 95%
   interval of mean(vLLM KV Packet − Transformers canary KV Packet) on the same
   examples contains zero, and the point difference is within ±0.05.

Differences use an example-level paired bootstrap with 10,000 resamples, seed
260413226, and percentile 95% intervals, as in the Transformers canary. Pairs
join on example id: Vanilla and KV Packet across their two jobs, and vLLM KV
Packet with the `kv_packet` scores in the
[Transformers canary's record](../kv-packet-quality-v2-canary/kv-packet-quality-v2-canary.json).

If both decisions pass, KV Packet's `engine_validation` and `live_canary`
become `passed`. If either fails, this README reports what failed, and the field
is reviewed with the user before it changes, since a failure may come from the
harness rather than the method.

### Reported Without Entering A Decision

- each arm's mean primary metric on each dataset, with 95% intervals;
- KV Packet − baseline prefill against the Quality v2 non-inferiority bar (a
  lower bound at or above −0.02), and Vanilla − baseline prefill;
- KV Packet − Vanilla on Biography and NIAH, which have one document per prompt,
  against a no-harm reference of −0.02;
- each arm's shift from its Transformers canary counterpart (baseline, Vanilla,
  and KV Packet), so that KV Packet's shift can be read against the engine's;
- whether baseline prefill returns the same text in the Vanilla and KV Packet
  jobs of each dataset;
- parser statuses, the share of answers that hit the token cap, and completion
  lengths;
- latency: each arm's median time to first token and time to completion, each
  cache arm's paired median TTFT speedup over its own job's baseline with a 95%
  bootstrap interval, and NIAH by length cell;
- the cached slots each KV Packet and Vanilla load injected, and each job's
  cluster-hours.

## Budget

Runs reserve cluster-hours under the ledger workload
`kv-packet-vllm-validation`, capped at 15. A job that loses its cluster to AWS
capacity is retried at most once. If a run would exceed the cap, the remaining
jobs do not run, and this README names them.

## Results

Decisions: `engine_validation`: **passed**, `live_canary`: **passed**. All ten
jobs completed on their first attempt. The evidence record is
[`kv-packet-vllm-canary.json`](kv-packet-vllm-canary.json)
(`closed_record_sha256`
`255138da8d004e58781de797da95b66c0d43d4ac17b5c96240483c36710ed2e0`). For each
example and arm it keeps the primary score, the parser status, the completion
length, both latencies, and the first 16 hex characters of the SHA-256 of the
output and of the logical prompt; for each cache load, the slots it injected and
the slots its handoff holds. It has no prompts, documents, answers, or model
output. [`verify_vllm_canary.py`](verify_vllm_canary.py) recomputes every
statistic, condition, and decision below from those rows and the Transformers
canary's record:

```bash
python benchmarks/appendix/kv-packet-vllm-canary/verify_vllm_canary.py
```

`dataset_prep` gives each Biography row an opaque example id
(`opaque_biography_example_id`), so the served Biography examples do not carry
the Transformers canary's ids. They are the same rows: the staged file's first
200, in order, with the same documents, question, and answer, which was checked
on CPU before the analysis. The record keys Biography rows by the canary's ids
and keeps the served ids in `prepared_example_ids`; Biography's comparison with
the canary therefore pairs by position. HotpotQA, MuSiQue, and NIAH keep their
ids, and the decisions use only HotpotQA and MuSiQue.

### Engine Validation

1. **Gate: passed.** All six KV Packet jobs passed the release benchmark's
   publication gate, with every cache request (20 per smoke job, 200 or 54 per
   paired job) attesting exactly one successful cold load.
2. **Whole cached prefix: passed.** Every one of the 700 KV Packet loads,
   warmups included, started at slot 0 and ended at its handoff's last slot. In
   659 of them the prefix ended inside a 16-token block, so the provider wrote
   that partial final block itself. Vanilla's loads stopped at the last whole
   block in 621 of 658 requests and left the rest to vLLM, as designed.
3. **Load strategies: passed.** All 20 smoke examples returned the same KV
   Packet text with `layerwise` and `serial` loads.

### Answer Quality

Mean primary metric, with 95% bootstrap intervals. Baseline prefill is the
Vanilla job's; the last column is the Transformers canary's KV Packet arm on the
same examples:

| Dataset | Metric | Baseline prefill | Vanilla | KV Packet | Transformers KV Packet |
| --- | --- | ---: | ---: | ---: | ---: |
| HotpotQA | Exact match | 0.510 [0.440, 0.580] | 0.215 [0.160, 0.275] | 0.350 [0.285, 0.415] | 0.360 |
| MuSiQue | Answer exact match | 0.225 [0.170, 0.285] | 0.005 [0.000, 0.015] | 0.070 [0.035, 0.105] | 0.070 |
| Biography | Exact match | 0.040 [0.015, 0.070] | 0.040 [0.015, 0.070] | 0.065 [0.035, 0.100] | 0.060 |
| NIAH | Accuracy | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 1.000 |

Paired differences. KV Packet and Vanilla are each compared with their own job's
baseline:

| Dataset | KV Packet − Vanilla | KV Packet − baseline | Vanilla − baseline | vLLM − Transformers KV Packet |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | +0.135 [+0.065, +0.205] | −0.170 [−0.240, −0.100] | −0.295 [−0.365, −0.225] | −0.010 [−0.025, +0.000] |
| MuSiQue | +0.065 [+0.035, +0.100] | −0.155 [−0.210, −0.100] | −0.220 [−0.280, −0.160] | +0.000 [+0.000, +0.000] |
| Biography | +0.025 [+0.000, +0.050] | +0.025 [+0.000, +0.050] | +0.000 [+0.000, +0.000] | +0.005 [+0.000, +0.015] |
| NIAH | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

- **KV Packet beats Vanilla in vLLM: passed.** It is ahead by 0.135 on HotpotQA
  (42 examples won, 15 lost) and 0.065 on MuSiQue (13 won, none lost), and both
  intervals lie above zero. The Transformers canary measured +0.150 and +0.065.
- **Comparable with the Transformers reference: passed.** On MuSiQue every KV
  Packet score matches the canary's. On HotpotQA two examples score lower in
  vLLM and none higher, so the difference is −0.010 and its interval's upper
  bound is exactly zero. Baseline prefill moved on four HotpotQA and four
  MuSiQue examples between the two engines (see below), so KV Packet's shift is
  no larger than the engine's.
- **Against baseline prefill,** KV Packet closes 46% of Vanilla's gap on
  HotpotQA (0.135 of 0.295) and 30% on MuSiQue (0.065 of 0.220), close to the
  canary's 48% and 28%, and neither meets the Quality v2 non-inferiority bar.
- **No harm on one-document prompts.** On Biography and NIAH, KV Packet −
  Vanilla is +0.025 [+0.000, +0.050] and +0.000, above the −0.02 reference.

### Engine Shift And Agreement Between Runs

Each arm's vLLM score minus its Transformers canary counterpart on the same
examples, and how often baseline prefill returned the same text in the Vanilla
and KV Packet jobs:

| Dataset | Baseline prefill | Vanilla | KV Packet | Baseline text identical across jobs |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | −0.010 | +0.005 | −0.010 | 192/200 |
| MuSiQue | −0.010 | +0.000 | +0.000 | 182/200 |
| Biography | −0.005 | −0.005 | +0.005 | 191/200 |
| NIAH | +0.000 | +0.000 | +0.000 | 54/54 |

Greedy decoding in vLLM 0.30.0 was not bit-reproducible across these jobs: on
the same L4 node type, wheel, and inputs, baseline prefill gave different text
for 4–9% of the QA examples. Comparisons across jobs, such as KV Packet against
Vanilla, carry that noise; each cache arm's latency and its difference from
baseline use its own job's baseline.

### Answer Format

| Dataset | Answer parsed (baseline / Vanilla / KV Packet) | Hit the 256-token cap | Mean completion tokens |
| --- | ---: | ---: | ---: |
| HotpotQA | 100.0% / 93.5% / 100.0% | 0.0% / 0.5% / 0.0% | 17.5 / 29.7 / 14.8 |
| MuSiQue | 100.0% / 84.5% / 100.0% | 0.0% / 6.5% / 0.0% | 24.1 / 102.4 / 22.4 |
| Biography | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% | 14.6 / 14.6 / 14.1 |
| NIAH | 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% | 16.0 / 16.0 / 16.0 |

As in the Transformers canary, KV Packet keeps baseline prefill's answer format
everywhere, while Vanilla loses the `<final_answer>` block on up to 15.5% of
MuSiQue answers and runs to the token cap on 6.5%.

### Latency

One request at a time on one L4, every cache load a cold-attested `layerwise`
read inside the request's time to first token (TTFT). Each speedup is the job's
baseline median TTFT divided by the cache arm's median TTFT, with a 95%
bootstrap interval:

| Dataset | Median TTFT, s (baseline / Vanilla / KV Packet) | TTFT speedup, Vanilla | TTFT speedup, KV Packet | Median time to completion, s (Vanilla / KV Packet) |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 0.458 / 0.137 / 0.145 | 3.33× [3.29, 3.39] | 3.19× [3.11, 3.24] | 0.536 / 0.542 |
| MuSiQue | 0.539 / 0.160 / 0.179 | 3.36× [3.29, 3.40] | 2.98× [2.92, 3.06] | 3.655 / 0.609 |
| Biography | 0.094 / 0.080 / 0.080 | 1.18× [1.17, 1.20] | 1.16× [1.15, 1.18] | 0.507 / 0.478 |
| NIAH | 3.944 / 0.695 / 0.698 | 5.67× [5.04, 5.81] | 5.56× [5.38, 5.75] | 1.323 / 1.325 |

| NIAH length | Examples | Baseline (Vanilla job) | Vanilla | Baseline (KV Packet job) | KV Packet |
| --- | ---: | ---: | ---: | ---: | ---: |
| 8K | 18 | 1.614 | 0.360 | 1.594 | 0.364 |
| 16K | 18 | 3.944 | 0.695 | 3.882 | 0.698 |
| 32K | 18 | 10.963 | 1.465 | 10.768 | 1.479 |

| Dataset | Vanilla handoff slots | Vanilla injected | KV Packet handoff slots | KV Packet injected |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 2635.8 | 2628.2 | 2795.1 | 2795.1 |
| MuSiQue | 3050.7 | 3043.3 | 3370.6 | 3370.6 |
| Biography | 333.4 | 326.3 | 349.4 | 349.4 |
| NIAH | 19002.6 | 18995.6 | 19018.6 | 19018.6 |

- **TTFT:** KV Packet's first token comes 6% later than Vanilla's on HotpotQA
  (0.145 s against 0.137 s) and 12% later on MuSiQue (0.179 s against 0.160 s).
  Its handoffs hold 6% and 10% more slots, 16 per document, and it injects all
  of them. On Biography and NIAH the two are level. Vanilla's speedups here are
  close to the 0.3.1 release run on L4 (3.24× HotpotQA, 3.25× MuSiQue, 5.30× on
  16K NIAH).
- **Time to completion:** on MuSiQue KV Packet finishes in 0.609 s against
  Vanilla's 3.655 s, because Vanilla's answers average 102 tokens against 22.
  On HotpotQA the two are level.

### Jobs And Cost

| Job | Dataset | Examples | Cache arm | Loads | Gate | Cold-attested requests | Loads covering the whole prefix | Cluster-hours |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | ---: |
| `smoke-layerwise` | HotpotQA | 20 | kv_packet | layerwise | passed | 20 | 21/21 | 0.30 |
| `smoke-serial` | HotpotQA | 20 | kv_packet | serial | passed | 20 | 21/21 | 0.28 |
| `vanilla-hotpotqa` | HotpotQA | 200 | vanilla_prefill | layerwise | passed | 200 | 8/201 | 0.60 |
| `kv-packet-hotpotqa` | HotpotQA | 200 | kv_packet | layerwise | passed | 200 | 201/201 | 0.59 |
| `vanilla-musique` | MuSiQue | 200 | vanilla_prefill | layerwise | passed | 200 | 11/201 | 0.91 |
| `kv-packet-musique` | MuSiQue | 200 | kv_packet | layerwise | passed | 200 | 201/201 | 0.79 |
| `vanilla-biography` | Biography | 200 | vanilla_prefill | layerwise | passed | 200 | 13/201 | 0.33 |
| `kv-packet-biography` | Biography | 200 | kv_packet | layerwise | passed | 200 | 201/201 | 0.33 |
| `vanilla-niah` | NIAH | 54 | vanilla_prefill | layerwise | passed | 54 | 5/55 | 1.02 |
| `kv-packet-niah` | NIAH | 54 | kv_packet | layerwise | passed | 54 | 55/55 | 0.99 |

The ten jobs used 6.14 of the workload's 15 cluster-hours, with no capacity
misses. Loads include each job's warmup request. Every job ran on `g6.8xlarge`
(NVIDIA L4, driver 580.196.07) with vLLM 0.30.0+cu129, torch 2.13.0+cu129,
transformers 5.12.1, and the Cachet wheel built from
`dbff5aebc635975a1512aa7fc0bf588af119a4aa` (SHA-256
`50496289251c778c660c950b72368b5f3b42204f35a52f07ae75a67635524477`). Run IDs
are in the record as supplementary provenance; the raw outputs stay on the
team's Databricks Volume.
