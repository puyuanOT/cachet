# InfoFlow KV And CacheBlend vLLM Canary (Qwen3-4B-Instruct-2507)

Status: **resumed after review; four jobs pending.** The run stopped under its rules when
InfoFlow KV missed one engine condition and CacheBlend did not beat Vanilla KV; see the
[outcome at the stop](#outcome-at-the-stop). The user then replaced InfoFlow KV's missed
condition, **after its results were seen**, and kept CacheBlend for the full evaluation
([Amendment 2](#amendment-2-after-the-stop-one-changed-condition)).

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

## Outcome At The Stop

Nine of the twelve live canary jobs finished. Their results show that two registered
conditions cannot be met, so the NIAH jobs and the latency smoke did not run.

| Condition | InfoFlow KV | CacheBlend |
| --- | --- | --- |
| Engine 1, gate | Passed on HotpotQA, MuSiQue, and Biography; NIAH not run | Same |
| Engine 2, KV against vLLM's own | **Passed** | **Passed** |
| Engine 3, token choice | **Passed** | **Passed** |
| Engine 4, same answers as the authors' code | **Failed** | Does not apply |
| Live canary, beats Vanilla KV | Its condition holds on both datasets, but engine validation must pass first | **Failed** on both datasets |

### Engine Checks

| Measure | InfoFlow KV | CacheBlend | Limit |
| --- | ---: | ---: | ---: |
| Largest pooled distance from vLLM's KV over the change, keys / values | 0.040 / 0.068 | 0.036 / 0.056 | 0.25 |
| Layer-0 distance over the KV's size, keys / values | 0.003 / 0.002 | 0.004 / 0.003 | 0.02 |
| Unselected KV unchanged | 40 of 40 examples | 40 of 40 examples | all |
| Median share of chosen tokens that the reference also chose | 0.986 HotpotQA, 0.991 MuSiQue (authors' code) | 0.995 (vLLM's keys) | 0.9; 0.95 |
| Same answer as the authors' code, of 100 | 89 HotpotQA, 77 MuSiQue | | 90 |

### Answer Quality

Mean primary metric over 200 examples, one L4 job per cache arm. Full prefill scored the
same in all three jobs of each dataset.

| Dataset | Full prefill | Vanilla KV | InfoFlow KV | CacheBlend |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA (exact match) | 0.520 | 0.205 | 0.380 | 0.220 |
| MuSiQue (answer exact match) | 0.225 | 0.005 | 0.095 | 0.015 |

| Difference, 95% interval | HotpotQA | MuSiQue |
| --- | ---: | ---: |
| InfoFlow KV − Vanilla KV | +0.175 [+0.110, +0.240] | +0.090 [+0.050, +0.135] |
| CacheBlend − Vanilla KV | +0.015 [−0.050, +0.080] | +0.010 [−0.010, +0.030] |
| InfoFlow KV − CacheBlend | +0.160 [+0.110, +0.215] | +0.080 [+0.040, +0.125] |
| InfoFlow KV − full prefill | −0.140 [−0.205, −0.080] | −0.130 [−0.185, −0.075] |

These intervals are preliminary: they use the registered resamples and seed, but not yet
the verifier's own draws.

### Why Engine Condition 4 Failed

The evidence points to the threshold rather than to Cachet, but it was looked at after the
failure:

- **The authors' code does not agree with itself much more often.** On the same MuSiQue
  prompts, run on a CPU instead of an L40S, it chose a median 0.990 of the same tokens
  and gave the same answer on 78 of 100.
- **Scores agree.** On the 100 reference examples Cachet and the authors' code score 0.410
  and 0.390 on HotpotQA and 0.100 and 0.100 on MuSiQue. On each dataset only 2 examples
  score differently.
- **Exact text is a strict test here.** In the [Attuner canary](../attuner-vllm-canary/),
  between Transformers and vLLM on the same 100 MuSiQue examples, full prefill gave
  identical text on 92, Attuner on 93, and Vanilla KV on 29.

### Why CacheBlend Did Not Help

- **It is not an implementation fault that these checks can see.** Its recomputed KV and its
  token choice both match vLLM's own.
- **Another selection rule did not rescue it.** The InfoFlow KV authors' own CacheBlend arm
  compares values and overwrites all of layer 1. Run on CPU on the first 60 HotpotQA
  examples, it scored 0.333, against 0.317 for Cachet's CacheBlend, 0.283 for Vanilla KV,
  and 0.467 for InfoFlow KV.
- **It spends its budget on document openings.** On HotpotQA, 44% of its chosen tokens are
  among a document's first 20, against 16% for InfoFlow KV.

### Latency And Cost

On the L4, with cold loads and one request at a time, the median time to first token on
HotpotQA was 0.468 s for full prefill, 0.139 s for Vanilla KV, 0.340 s for InfoFlow KV, and
0.313 s for CacheBlend. On MuSiQue it was 0.529 s, 0.162 s, 0.386 s, and 0.357 s.

The phase has used 7.18 of its 50 GPU-hours. Two NIAH jobs were refused a node by the AWS
account's vCPU quota and count as capacity losses, 0.01 GPU-hours. The evidence record is
not committed, because the verifier expects the NIAH jobs and the latency smoke.

## Amendment 2: After The Stop, One Changed Condition

Recorded on December 21, 2026, after every result above was seen and before the NIAH jobs
and the latency smoke. The user decided:

- **InfoFlow KV's engine condition 4 is replaced.** It asked for the authors' code's answer
  on at least 90 of 100 examples, which InfoFlow KV failed. It now asks for the same
  *scores*: on each of HotpotQA and MuSiQue, over the 100 reference examples, the 95%
  interval of mean(Cachet − authors' code) of the primary metric contains 0, and the point
  difference is within ±0.05. This is the form and tolerance the
  [Attuner canary](../attuner-vllm-canary/) uses against its Transformers reference.
  **The results above already meet the new condition**, so it was chosen knowing it would
  pass: +0.020 [+0.000, +0.050] on HotpotQA, where the interval only just reaches 0, and
  +0.000 [−0.030, +0.030] on MuSiQue. A pass of InfoFlow KV's `engine_validation` rests on it, and every report of that
  pass must say so. The original condition's result stays in the record as failed.
- **CacheBlend stays in the final comparison**, as a reference arm, for its full
  evaluation. Its live canary failed, and nothing here changes that.
- **The remaining jobs run:** NIAH for Vanilla KV, InfoFlow KV, and CacheBlend, and the 16K
  latency smoke.

Every other condition and threshold is unchanged.
