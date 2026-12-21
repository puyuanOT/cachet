# Attuner vLLM Canary (Qwen3-4B-Instruct-2507)

Status: **pre-registered; runs pending.** The protocol and decision rules below
are fixed before any vLLM run. Results are added below them without changing
them.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)). The
[Transformers canary](../attuner-quality-v2-canary/) trains Attuner adapters for
Qwen3-4B-Instruct-2507 and compares them with Vanilla KV outside any engine.
[`docs/attuner.md`](../../../docs/attuner.md) then added Attuner's vLLM serving
path: Vanilla KV's payloads, complete prefix coverage, and a merged checkpoint
that the provider binds to every artifact. This canary runs that path on vLLM
for the first time, as
[KV Packet's vLLM canary](../kv-packet-vllm-canary/) did for KV Packet. It
covers steps 6 to 8 of the
[OpenTable GPU escalation path](../../../docs/adding-a-kv-method.md#opentable-gpu-escalation-path)
and decides Attuner's `engine_validation` and `live_canary` lifecycle fields.

It runs only if the Transformers canary's decision (G1) passes.

## What Runs

Every job is Cachet's vLLM release benchmark, run by the
[resident-payload run's](../vllm-0300-l40s-resident-payloads/) same-node runner
(`same_node_runner.py`, which deletes each pass's local working directory after
it succeeds) on one long-lived node, from a Cachet wheel built at the commit
that adds this file. A job prepares one dataset, generates its handoffs on the
node, and serves baseline prefill and one cache arm, each from a fresh vLLM
server, one request at a time, after one warmup request per arm. Every cache
load is a cold read from local disk that the provider attests, and the run fails
if the release benchmark's publication gate does not pass. Attuner's cache arm
serves the merged checkpoint of the dataset's adapter, and baseline prefill
serves the base model.

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 weights and handoffs |
| Engine | vLLM 0.30.0 with Cachet's connector, in the pinned serving environment |
| Hardware | The team's dedicated Databricks `g6e.8xlarge` node (one NVIDIA L40S), hardware target `aws-g6e-l40s` |
| Data | The staged Quality v2 inputs of the Transformers canaries: the first 200 HotpotQA and the first 200 MuSiQue examples. SHA-256: `hotpotqa.jsonl` `c871d8536c48e8db5e39e2215ae5e9eb37260dbc4eb871816e2049f1863ae2dc`, `musique.jsonl` `f1404c3ccef4b1df8954525efc95f09ce26e4cbf39747372c06f452fd9d13c6a` |
| Prompt, decoding, scoring | Quality v2: one Qwen3 chat user turn, greedy decoding up to 256 tokens, the shared `<final_answer>` parser, and each dataset's primary metric (exact match for HotpotQA, `answer_em` for MuSiQue) |
| Loads | The release configuration: `layerwise` with 8 readers, each cache request's payload files evicted from the page cache before it is sent, payload cache off |
| Merged checkpoints | One per dataset, built on the node before any vLLM job by `python -m cachet.attuner merge` from the base model's snapshot at the revision above and the Transformers canary's HotpotQA or MuSiQue adapter, in the Attuner reproduction's environment with the Cachet wheel on the path. Each checkpoint's `merged_checkpoint_sha256` and method config digest are added to this README as an amendment before any vLLM job |

NIAH and Biography do not run. Their examples have one document, no adapter is
trained for them, and Attuner's answers there are Vanilla KV's by construction.

### Jobs

| Phase | Jobs | Examples | Cache arm | Loads |
| --- | --- | --- | --- | --- |
| Smoke | `smoke-layerwise`, `smoke-serial` | HotpotQA, first 20 | Attuner (HotpotQA checkpoint) | `layerwise`, then `serial` |
| Paired | `vanilla-hotpotqa`, `attuner-hotpotqa` | HotpotQA, first 200 | Vanilla, Attuner (HotpotQA checkpoint) | `layerwise` |
| Paired | `vanilla-musique`, `attuner-musique` | MuSiQue, first 200 | Vanilla, Attuner (MuSiQue checkpoint) | `layerwise` |

Each job also runs baseline prefill on its examples. The jobs run one at a time
on the node, the smoke jobs first. The paired jobs start only after both smoke
jobs complete.

## Decision Rules

### Engine Validation

`engine_validation` becomes `passed` if all four hold:

1. Every Attuner job (both smoke jobs and both paired Attuner jobs) completes and
   passes the release benchmark's publication gate: arms isolated, and every
   cache request attests exactly one successful cold load.
2. Every Attuner load, warmup or measured, covers its handoff's whole cached
   prefix: its provider telemetry has `source_token_start` 0 and
   `source_token_end` equal to `handoff_total_tokens`.
3. In the smoke jobs, every Attuner request returns the same text with
   `layerwise` and `serial` loads.
4. Every Attuner job's artifacts carry a `reader_lora` adapter record whose
   `merged_checkpoint_sha256` is the digest of the checkpoint its cache arm
   served, as recorded below. The run checks every file of that checkpoint
   against its sidecar before the server starts, and the provider checks each
   artifact's record against the served checkpoint's sidecar at every load.

### Live Canary

Evaluated only if engine validation passes. `live_canary` becomes `passed` if
both hold on HotpotQA and on MuSiQue:

1. **Attuner beats Vanilla in vLLM:** the 95% interval of mean(Attuner −
   Vanilla) of the primary metric lies above zero.
2. **Attuner in vLLM is comparable with the Transformers reference:** the 95%
   interval of mean(vLLM Attuner − Transformers canary Attuner, per-dataset
   adapter) on the same examples contains zero, and the point difference is
   within ±0.05.

Differences use an example-level paired bootstrap with 10,000 resamples, seed
260936722, and percentile 95% intervals, as in the Transformers canary. Pairs
join on example id: Vanilla and Attuner across their two jobs, and vLLM Attuner
with the Transformers canary's `attuner` arm.

If both decisions pass, Attuner's `engine_validation` and `live_canary` become
`passed`. If either fails, this README reports what failed, and the field is
reviewed with the user before it changes, since a failure may come from the
harness rather than the method.

### Reported Without Entering A Decision

- each arm's mean primary metric on each dataset, with 95% intervals;
- Attuner − baseline prefill against the Quality v2 non-inferiority bar (a
  lower bound at or above −0.02), and Vanilla − baseline prefill;
- each arm's shift from its Transformers canary counterpart (baseline, Vanilla,
  and Attuner), so that Attuner's shift can be read against the engine's;
- whether baseline prefill returns the same text in the Vanilla and Attuner jobs
  of each dataset;
- parser statuses, the share of answers that hit the token cap, and completion
  lengths;
- latency: each arm's median time to first token and time to completion, and
  each cache arm's paired median TTFT speedup over its own job's baseline with a
  95% bootstrap interval;
- the cached slots each Attuner and Vanilla load injected, and each job's
  run-hours.

## Amendment 1: Merged Checkpoints (Before Any vLLM Run)

The [Transformers canary](../attuner-quality-v2-canary/) passed G1, so this
canary runs. Both merged checkpoints were built on the node as described above,
by the Cachet wheel built at `a797d78bfe829a17bb1ca85bb388e4162d035e4a`
(SHA-256 `dbcc212c1c7911f7e8e6824b0556457963861cc9d5cef70e680aed913ddf03be`),
from the base snapshot's 12 files. `python -m cachet.attuner verify` passed for
both:

| Dataset | Adapter SHA-256 | Training-config digest | `merged_checkpoint_sha256` | Method config digest |
| --- | --- | --- | --- | --- |
| HotpotQA | `7cb2a6523303dff36c33ebc792a99dce442a7a43c574a12318bb61a9c7629881` | `b464e621ac3817db9f71ab02fc132b7312197f6d0a9b47a164c30645db4f4068` | `d46bb5040bfe6fb0753478fb6436c2f91ce222fdc009c64fdbd5c973682830aa` | `f4ccdeb0bd0772f43b3d1e155f6fbe74c9a5f785fae01d4ca48c16229d406511` |
| MuSiQue | `54afa1c8ba950e8d9179df36f102c626173e367ac0e80e0c3efa6c694f5c6963` | `4172f8406dd6898fa0bb8af7d2dc63ccc595897c57e68bb9e056a6a633e91ecf` | `5e7209ba3cdcb0486943e1f70d0f05dc621153adfe42641e9e958254959a74f3` | `718c704479127d598db8158e7fdcf7260188f0b12d00e5a249f326bb94b5eebe` |

The adapter and training-config digests are the Transformers canary's. Each
Attuner job declares its checkpoint's `merged_checkpoint_sha256` and method
config digest. The merge job took 0.02 run-hours.

## Budget

These jobs count against Phase 1B's 80 GPU-hour cap, shared with the
Transformers canary, under the workload `attuner-integration`. On the dedicated
single-GPU node, each job's run time is recorded, failed jobs included. The six
jobs should take about 4. A job that fails for a reason other than losing the
node is rerun once. If a run's projection would pass 20 GPU-hours, the remaining
jobs do not run, and this README names them.
