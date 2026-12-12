# KV Packet vLLM Canary (Qwen3-4B)

Status: **pre-registered; runs pending.** This file fixes the protocol and the
decision rules before any GPU run. Results are added below them without
changing either.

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
