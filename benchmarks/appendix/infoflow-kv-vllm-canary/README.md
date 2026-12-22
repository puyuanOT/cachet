# InfoFlow KV And CacheBlend vLLM Canary (Qwen3-4B-Instruct-2507)

Status: **pre-registered; runs pending.**

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)). The
[upstream reproduction](../infoflow-kv-upstream-reproduction/) measured InfoFlow KV
with the authors' code. [`docs/infoflow-kv.md`](../../../docs/infoflow-kv.md) then
added selective recomputation to Cachet's vLLM provider, for InfoFlow KV and for
CacheBlend as a reference. This canary checks that the provider computes what the
methods define, runs both methods on the examples of the
[KV Packet](../kv-packet-vllm-canary/) and [Attuner](../attuner-vllm-canary/)
canaries, and decides each method's `engine_validation` and `live_canary` lifecycle
fields. It covers steps 6 to 8 of the
[OpenTable GPU escalation path](../../../docs/adding-a-kv-method.md#opentable-gpu-escalation-path).

The upstream reproduction did not meet its own rule: InfoFlow KV beat no recompute on
all three counted datasets, but its MuSiQue F1 was 0.0395 above the paper's, outside
the ±0.03 tolerance, and its `upstream_reproduction` is `not_reproduced`. The user saw
that result and decided to run this canary anyway, before any of it ran. Nothing below
depends on the paper's scores: the checks compare Cachet with vLLM itself and with the
authors' code. Whatever this canary decides, InfoFlow KV stays `not_reproduced`.

## What Runs

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 weights and handoffs |
| Engine | vLLM 0.30.0 with Cachet's connector, in the pinned serving environment, from a Cachet wheel built at the commit that adds this file |
| Methods | `infoflow_kv` and `cacheblend` with their fixed configurations: 15% of the cached tokens, InfoFlow KV's question attention at layers 22–25, CacheBlend's layer-1 key change |
| Data | The canaries' Quality v2 inputs: the first 200 HotpotQA, MuSiQue, and Biography examples and the first 54 NIAH examples. [`campaign-plan.json`](campaign-plan.json) has every input's SHA-256 |
| Prompt, decoding, scoring | Quality v2: one Qwen3 chat user turn, greedy decoding up to 256 tokens, the shared `<final_answer>` parser, and each dataset's primary metric |

### 1. Overwrite Emulation

[`engine_validation.py`](engine_validation.py) asks vLLM itself for the answer to the
recomputation. It serves each request through Cachet's connector and copies the
request's KV before and after the recomputation. It then serves the same prompt with no
handoff. vLLM computes every token, and just before each layer's attention the script
replaces every *unselected* context token's KV with Vanilla KV's. The selected tokens
therefore attend to the same mix of cached and recomputed KV, through vLLM's own
modules and attention kernel. One job covers the first 20 HotpotQA and 20 MuSiQue
examples for each method.

### 2. Upstream Reference

[`upstream_reference.py`](upstream_reference.py) runs the InfoFlow KV authors' code on
the first 100 HotpotQA and 100 MuSiQue examples of the canary, with the same model and
the [reproduction's patch](../infoflow-kv-upstream-reproduction/qwen3_4b_instruct.patch),
without the sink token. The reproduction's own Qwen3-4B runs cannot serve as the
reference: they do not save which tokens were chosen, and they use the authors'
prompts. [`prepare_upstream_inputs.py`](prepare_upstream_inputs.py) writes the canary's
prompts as token ids, split into segments where Cachet splits them and cut at the last
whole 16-token block, so both sides cache exactly the same tokens. CacheBlend has no
upstream reference: the authors' CacheBlend arm uses another selection rule.

### 3. Live Canary

Cachet's vLLM release benchmark on every canary example, one job per dataset for each
of Vanilla KV, InfoFlow KV, and CacheBlend. Each job also serves full prefill, one
request at a time, each arm from a fresh server, with cold `layerwise` loads and 8
readers. NIAH and Biography prompts have one document. InfoFlow KV recomputes nothing
there, and neither method can differ from Vanilla KV beyond numerical noise.

### 4. Latency Smoke

The HotpotQA 16K input of the [BF16 latency run](../vllm-0300-bf16-latency/): 32
examples of 16,384 tokens, one request at a time, 256 forced output tokens, for the
same three methods in one job on one L40S. Reported only.

## Hardware And Order

The emulation and the live canary run on on-demand `g6.8xlarge` nodes (one NVIDIA L4),
several at once. The upstream reference and the latency smoke run on an L40S: the
team's dedicated `g6e.8xlarge` node or an on-demand one. On-demand nodes end with their
job. The live canary and the latency smoke start only after checks 1 and 2 have passed
all their conditions that do not need the live canary's answers.

## Decision Rules

### Engine Validation

A method's `engine_validation` becomes `passed` if all of these hold for it:

1. **Gate.** Each of its four live canary jobs passes the release benchmark's
   publication gate, and every cache request recomputed its tokens once for each load,
   with the method's own selection and count.
2. **KV.** In the overwrite emulation, every unselected token's KV is unchanged, bit
   for bit. Over the selected tokens of all 40 examples, in every layer from 1 to 35,
   and for keys and values separately, the distance between Cachet's KV and vLLM's is
   at most 0.25 of the distance between Vanilla's KV and vLLM's. At layer 0, whose KV
   depends only on the token itself, the distance is at most 0.02 of the size of
   vLLM's KV. Distances are Euclidean norms over all those tokens.
3. **Token choice.**
   - InfoFlow KV: on each of HotpotQA and MuSiQue, over the 100 reference examples, the
     median share of Cachet's chosen tokens that the authors' code also chose is at
     least 0.9.
   - CacheBlend: over the 40 emulation examples, the median share of its chosen tokens
     that vLLM's own layer-1 keys also choose is at least 0.95.
4. **Answers** (InfoFlow KV only). On each of HotpotQA and MuSiQue, at least 90 of the
   100 reference examples have the same answer in the live canary and from the authors'
   code: the Quality v2 parser extracts the same text from both outputs, or the outputs
   are identical.

The tolerances allow for bfloat16. They were set from CPU trials with this model and
real prompts, comparing Cachet's algorithm with Transformers running the same emulation:

- **In float32**, on two examples, the two agree to within 0.0005 of the change in every
  layer.
- **In bfloat16**, on 8 HotpotQA and 8 MuSiQue examples outside the ones registered here,
  the distances in condition 2, pooled over each method's 16 examples, were at most 0.18
  of the change in any layer, with medians across layers of 0.04 to 0.09. Between
  Transformers' own two attention kernels they were at most 0.14.
- **Single examples vary more.** One reached 0.74 in one layer, and 0.06 to 0.21 when
  repeated eight times. bfloat16 on that CPU is not repeatable even for a plain
  Transformers forward pass. Condition 2 therefore pools all 40 examples.
- **Token choice.** The two kernels chose 97% to 100% of the same tokens in 15 of 16
  trials and 93% in the other.

### Live Canary

Evaluated for a method only if its engine validation passes. Its `live_canary` becomes
`passed` if every canary example is scored and, on HotpotQA and on MuSiQue, the 95%
interval of mean(method − Vanilla KV) of the primary metric lies above zero.

Differences use an example-level paired bootstrap with 10,000 resamples, seed
260305353, and percentile 95% intervals. Pairs join on example id across jobs.

If a decision fails, this README reports what failed, the runs stop, and the field is
reviewed with the user before it changes.

### Reported Without Entering A Decision

- each arm's mean primary metric on each dataset, with 95% intervals; each method
  against full prefill, and InfoFlow KV against CacheBlend;
- how often each method's answer equals Vanilla KV's on NIAH and Biography;
- how often the emulation and Cachet's path return the same tokens;
- the recomputation's share of the cached tokens and its time;
- median time to first token and time to completion per arm, in the live canary and in
  the latency smoke;
- parser statuses, completion lengths, and each job's GPU-hours.

## Amendment 1: Which Conditions Gate The Live Canary (Before Any Result)

Recorded while checks 1 and 2 were waiting for nodes. The live canary was to start once
the checks had passed every condition that does not need its answers. InfoFlow KV's
token choice cannot be decided before it either: that condition covers 100 examples per
dataset, the overwrite emulation runs only 20 of them, and Cachet's choices for the rest
are in the live canary's own telemetry. So the live canary and the latency smoke start
once the emulation has passed conditions 2 (both methods) and 3 (CacheBlend) and the
upstream reference has finished. No condition or threshold changes.

## Budget

Phase 2B is capped at 50 GPU-hours under the workload `selective-recompute`: node-hours
× GPUs per node from the cluster request to its end for on-demand jobs, attempts lost
to capacity included, and run time on the dedicated node. Expected: about 1 for the two
checks, 12 for the live canary, and 2 for the latency smoke. A job that fails for any
reason other than losing its node is rerun once; if the cause is in this folder's
scripts, the fix is recorded here as an amendment first. If the projection passes 40, the
remaining jobs wait for the user.
