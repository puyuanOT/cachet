# KV Packet Quality v2 Canary (Qwen3-4B)

Status: **complete; `kv_packet_beats_vanilla`.** The protocol and decision rule
below were committed in `c8896f43f99b03baaa504356d73aba07dcb9f46c` before any
GPU run and are unchanged; the [results](#results) follow them.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)). The
[upstream reproduction](../kv-packet-upstream-reproduction/) showed that KV
Packet works on upstream's own prompts. This canary asks the next question in
its integration plan: do upstream's adapters still beat Cachet's Vanilla KV
under Cachet's Quality v2 prompts? It runs in Transformers only, so it makes no
serving claim, and it checks Cachet's new KV Packet generator against upstream's
code first.

## Arms

Every arm uses the same model, prompt, greedy decode loop, and scorer. Cached
arms compute each segment's KV alone, store keys before RoPE, and rotate them to
the segment's absolute offset with `document_kv_cache.rope.apply_rope_to_keys`,
as Cachet's vLLM provider does. The question and the assistant-turn opener run
live after the cached prefix.

| Arm | Cached prefix |
| --- | --- |
| `baseline_prefill` | None; the whole prompt runs in one forward pass |
| `vanilla_prefill` | Cachet's per-document segments from `benchmark_cache_prefix_segments`: the instructions and the `Documents:` header ride on the first document's segment |
| `kv_packet` | The instructions and header as their own unwrapped segment, as upstream treats its preamble, then each document segment wrapped in the dataset's upstream adapter with `document_kv_cache.kv_packet.compute_document_kv`. The 16 adapter slots per document take positions, so the question starts after the last trailer |
| `kv_packet_without_adapters` | `kv_packet`'s segmentation without the adapter, to separate the adapters' effect from the segmentation change |

## Fixed Setting

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 |
| Data | Cachet's staged Quality v2 inputs, the same files the release benchmark uses, taking the first 200 examples of each. NIAH's first 200 cycle through all nine length and depth cells. SHA-256: `biography.jsonl` `8996bd76ed7b86c0f82a6eccdedaef1e37c5f2bcdbe359c787feb1dea9f03168`, `hotpotqa.jsonl` `c871d8536c48e8db5e39e2215ae5e9eb37260dbc4eb871816e2049f1863ae2dc`, `musique.jsonl` `f1404c3ccef4b1df8954525efc95f09ce26e4cbf39747372c06f452fd9d13c6a`, `niah.jsonl` `d6c2c9d988e1417c1434cc565602a4b2c4334f87808e96e7eed98caad69f2c39` |
| Prompt and scoring | Quality v2: `quality_v2_scorer_registry()`, the shared `<final_answer>` parser, and each dataset's primary metric (exact match for Biography and HotpotQA, `answer_em` for MuSiQue, accuracy for NIAH) |
| Decoding | Greedy, up to 256 new tokens, stopping at the model's end-of-sequence tokens |
| Adapters | Upstream's `packet_wrapper/qwen_3_4b/<dataset>/8_8.pt` at commit `abc8d2c72ef34e9dd4aafacb424f58fdbd72d534`: `hotpot_qa` for HotpotQA, `musique` for MuSiQue, `biography` for Biography, and `niah` (trained on RULER) for NIAH. Cachet digests: Biography `0570a9f5ae7c7df248c24484c894b04febdec9027727242355a50a54af5f6584`, HotpotQA `a79bbe7495f71f732b96a40bac0930c219d4fbe36f886e0aeac345e0cb719917`, MuSiQue `a252fd402313decd990e1784dbe2edcb5e38d3c2195f08e4d0583eb14b58c8d1`, NIAH `0234fbbc9733291b028ff2e7ec393619a3e325a9bd765a4cafb41f98d10a7283` |
| Generator | `document_kv_cache.kv_packet` as of commit `4c7591bae29c3c0650edb3fe5a6d96269d866efe` |
| Environment | The reproduction's isolated virtualenv from upstream's `requirements.txt` (torch 2.10.0+cu130, transformers 5.3.0), plus a Cachet wheel built from this branch |
| Hardware | Databricks AWS `g6e` (NVIDIA L40S) |
| Harness | [`kvp_canary.py`](kvp_canary.py) runs the arms and the fidelity check for one dataset. [`kvp_canary_job.py`](kvp_canary_job.py) is the Databricks job that verifies its inputs by SHA-256, builds the environment, and runs the harness for each dataset |

An example is skipped in every arm if either segmentation's independently
tokenized pieces do not compose to the prompt's leading tokens, which is the
same check Cachet's handoff generation applies. All 800 examples passed it on
CPU before the runs.

## Generator Fidelity

Before the arms run, the harness compares Cachet's
`compute_document_kv(..., adapter=...)` with upstream's `wrap` and
`get_kv_caches` on the first 50 KV Packet document segments of each dataset, in
bfloat16 on the GPU:

- values must match upstream's within the gap between two runs of upstream's
  own code on the same input, which is zero when the GPU is deterministic;
- keys, after Cachet rotates them to positions 0 onward, must match upstream's
  within 2% of each layer's largest key, the bound of the generator's existing
  pre-RoPE self-check. On CPU the rotation-rounding gap was 0.3%.

This replaces the integration plan's per-example-count check. In the
reproduction, environment changes alone moved 100-example F1 by up to 0.09, so
decode-level counts cannot isolate the generator, while these tensors are its
whole output.

## Statistics And Decision Rule

Each arm's score on a dataset is the mean of its per-example primary metric.
Differences use an example-level paired bootstrap with 10,000 resamples, seed
260413226, and percentile 95% intervals.

**Primary question:** KV Packet beats Vanilla if, on both multi-document
datasets (HotpotQA and MuSiQue), the 95% interval of
mean(`kv_packet` − `vanilla_prefill`) lies entirely above zero.

Reported without entering the decision:

- `kv_packet` − `vanilla_prefill` on Biography and NIAH, which have one document
  per prompt, against a no-harm reference of −0.02, the Quality v2 margin;
- `kv_packet` − `baseline_prefill` on each dataset, against the Quality v2
  non-inferiority bar of a lower bound at or above −0.02;
- `vanilla_prefill` − `baseline_prefill` and `kv_packet` −
  `kv_packet_without_adapters` on each dataset;
- parser statuses, the share of answers that hit the token cap, completion
  lengths, and Transformers timings on the L40S: offline document KV time and
  time to first token.

What follows:

- If fidelity passes and KV Packet beats Vanilla, the next step is the vLLM
  placeholder work in the integration plan, which changes serving code and so
  needs approval.
- If KV Packet does not beat Vanilla, the options are adapters retrained on the
  Quality v2 template, which also needs approval, or stopping.
- If fidelity fails, the canary draws no conclusion until the generator is
  fixed.

Runs reserve cluster-hours under the ledger workload
`kv-packet-quality-v2-canary`, capped at 10.

## Results

Decision: **`kv_packet_beats_vanilla`**. Generator fidelity passes, and on both
HotpotQA and MuSiQue the 95% interval of KV Packet − Vanilla lies above zero.
The evidence record is
[`kv-packet-quality-v2-canary.json`](kv-packet-quality-v2-canary.json)
(`closed_record_sha256`
`49ad86d4785b97d9418a48ed257af22849a776c7f30126a468ad5ce22d4ae709`). For each
example and arm it keeps the primary score, the parser status, the completion
length, whether the answer hit the token cap, and a SHA-256 of the prompt, but
no prompts, documents, answers, or model output.
[`verify_canary.py`](verify_canary.py), committed before the runs, recomputes
every mean, interval, criterion, and the decision from those scores:

```bash
python benchmarks/appendix/kv-packet-quality-v2-canary/verify_canary.py
```

Every example passed the segmentation check, so all 200 per dataset are scored
in every arm.

### Generator Fidelity

| Dataset | Documents | Adapter tensors equal upstream's | Largest value error | Upstream rerun gap | Largest key error, share of layer max |
| --- | ---: | --- | ---: | ---: | ---: |
| HotpotQA | 50 | Yes | 0 | 0 | 0.41% |
| MuSiQue | 50 | Yes | 0 | 0 | 0.40% |
| Biography | 50 | Yes | 0 | 0 | 0.39% |
| NIAH | 50 | Yes | 0 | 0 | 0.78% |

Cachet's values are bit-identical to upstream's on all 200 documents, and the
GPU was deterministic: two runs of upstream's code on the same input also
matched exactly. Keys differ only by the rounding of Cachet's float32
re-rotation, at most 0.78% of a layer's largest key against the 2% bound.
`load_kv_packet_adapter` returns the same header and trailer tensors as
upstream's `load_wrapper`.

### Primary Metric

Each arm's mean primary metric over 200 examples, with 95% paired bootstrap
intervals:

| Dataset | Metric | Full prefill | Vanilla | KV Packet | KV Packet without adapters |
| --- | --- | ---: | ---: | ---: | ---: |
| HotpotQA | Exact match | 0.520 [0.450, 0.585] | 0.210 [0.155, 0.270] | 0.360 [0.295, 0.425] | 0.200 [0.145, 0.255] |
| MuSiQue | Answer exact match | 0.235 [0.175, 0.295] | 0.005 [0.000, 0.015] | 0.070 [0.035, 0.105] | 0.010 [0.000, 0.025] |
| Biography | Exact match | 0.045 [0.020, 0.075] | 0.045 [0.020, 0.075] | 0.060 [0.030, 0.095] | 0.055 [0.025, 0.090] |
| NIAH | Accuracy | 0.990 [0.975, 1.000] | 0.990 [0.975, 1.000] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] |

| Dataset | KV Packet − Vanilla | KV Packet − full prefill | Vanilla − full prefill | KV Packet − without adapters |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | +0.150 [+0.080, +0.220] | −0.160 [−0.230, −0.090] | −0.310 [−0.385, −0.235] | +0.160 [+0.090, +0.230] |
| MuSiQue | +0.065 [+0.035, +0.100] | −0.165 [−0.220, −0.110] | −0.230 [−0.290, −0.170] | +0.060 [+0.025, +0.100] |
| Biography | +0.015 [−0.010, +0.040] | +0.015 [−0.010, +0.040] | +0.000 [+0.000, +0.000] | +0.005 [−0.020, +0.030] |
| NIAH | +0.010 [+0.000, +0.025] | +0.010 [+0.000, +0.025] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |

- **Primary question:** KV Packet beats Vanilla by 0.150 on HotpotQA and 0.065
  on MuSiQue, and both intervals lie above zero.
- **The adapters cause the gain.** Without them, KV Packet's segmentation
  scores the same as Vanilla on both datasets.
- **KV Packet does not reach full prefill.** It closes 48% of Vanilla's gap on
  HotpotQA (0.150 of 0.310) and 28% on MuSiQue (0.065 of 0.230). Neither
  dataset meets the Quality v2 non-inferiority bar: the lower bounds against
  full prefill are −0.230 and −0.220, against −0.02.
- **No harm on one-document prompts.** On Biography and NIAH, both
  KV Packet − Vanilla lower bounds (−0.010 and +0.000) are above the −0.02
  reference, and KV Packet meets the non-inferiority bar against full prefill.
  Biography's exact match is low in every arm, as in the sealed Quality v2
  report, which treats it as diagnostic only.

Full prefill and Vanilla score close to the sealed vLLM Quality v2 report on
the full datasets (HotpotQA 0.462 and 0.187, MuSiQue 0.182 and 0.008), so this
Transformers harness's baseline and Vanilla arms behave like Cachet's vLLM path
on these prompts.

### Answer Format

| Dataset | Answer parsed (full / Vanilla / KV Packet / without adapters) | Hit the 256-token cap | Mean completion tokens |
| --- | ---: | ---: | ---: |
| HotpotQA | 100.0% / 94.0% / 100.0% / 95.0% | 0.0% / 1.0% / 0.0% / 0.0% | 17.5 / 29.9 / 15.1 / 33.6 |
| MuSiQue | 100.0% / 87.5% / 100.0% / 82.5% | 0.0% / 4.5% / 0.0% / 7.5% | 23.2 / 100.1 / 22.6 / 111.3 |
| Biography | 100.0% / 100.0% / 100.0% / 99.5% | 0.0% / 0.0% / 0.0% / 0.0% | 14.5 / 14.6 / 14.1 / 14.1 |
| NIAH | 100.0% / 100.0% / 100.0% / 100.0% | 0.0% / 0.0% / 0.0% / 0.0% | 16.1 / 16.1 / 16.0 / 16.0 |

KV Packet keeps full prefill's answer format on every dataset. Vanilla and the
unwrapped segmentation lose the `<final_answer>` block on up to 17.5% of
MuSiQue answers and run to the cap on up to 7.5%, the failure mode the sealed
Quality v2 report shows for Vanilla.

### Exploratory: Answer F1

Not pre-registered and outside the decision. Token F1 gives partial credit
(HotpotQA's `f1`, MuSiQue's alias-max `answer_f1`); the record keeps each
example's value:

| Dataset | Full prefill | Vanilla | KV Packet | Without adapters | KV Packet − Vanilla |
| --- | ---: | ---: | ---: | ---: | ---: |
| HotpotQA | 0.635 | 0.291 | 0.451 | 0.280 | +0.160 [+0.090, +0.229] |
| MuSiQue | 0.329 | 0.037 | 0.142 | 0.034 | +0.105 [+0.065, +0.148] |

### Timings

Transformers on one L40S, given for reference only and not a Cachet serving
latency. Offline time builds every document's KV for one example; time to first
token covers rotating the cached keys and running the question live, or the
whole prompt for full prefill. Medians per example:

| Dataset | Mean cached slots (Vanilla / KV Packet) | Offline KV, s (Vanilla / KV Packet) | Time to first token, s (full / Vanilla / KV Packet) |
| --- | ---: | ---: | ---: |
| HotpotQA | 2,636 / 2,795 | 0.426 / 0.465 | 0.135 / 0.044 / 0.044 |
| MuSiQue | 3,051 / 3,371 | 0.849 / 0.894 | 0.159 / 0.045 / 0.045 |
| Biography | 334 / 350 | 0.042 / 0.081 | 0.040 / 0.043 / 0.043 |
| NIAH | 18,931 / 18,947 | 1.386 / 1.417 | 1.387 / 0.070 / 0.070 |

The adapters add 16 cache slots per document, 6% more on HotpotQA and 10% on
MuSiQue. KV Packet's extra offline time comes from its segmentation, which gives
the instructions their own forward pass: the arm without adapters takes the
same time (0.467 s on HotpotQA, 0.887 s on MuSiQue, 0.081 s on Biography).

### What Follows

Fidelity passes and KV Packet beats Vanilla, so the pre-registered next step is
the integration plan's vLLM work: placeholder tokens for the adapter slots in
the serving prompt. It changes serving code and needs approval.

The plan retrains adapters on Cachet's prompt template only if KV Packet loses
most of its gain under it, and it has not. In the reproduction, on upstream's
prompts and pooled F1, KV Packet beat no recompute by 0.143 on HotpotQA and
0.096 on MuSiQue. Here, on Quality v2 prompts and per-example F1 (exploratory),
it beats Vanilla by 0.160 and 0.105. Each dataset used its own upstream
adapter, so serving every dataset with one adapter would still need training.

### Runs And Cost

| Attempt | Node | Databricks run | Outcome | Cluster-hours |
| --- | --- | --- | --- | ---: |
| 1 | `g6e.12xlarge` | `275151141360816` | No AWS capacity after 20 minutes | 0.34 |
| 2 | `g6e.24xlarge` | `1002811374139214` | Cluster start timed out after 51 minutes without capacity | 0.85 |
| 3 | `g6e.2xlarge` | `203042813695573` | Succeeded: all four datasets in 1.9 hours on one L40S | 2.08 |

The ledger workload `kv-packet-quality-v2-canary` used 3.27 of its 10
cluster-hours, including 1.19 hours by the two attempts that waited for
capacity and never started. Run IDs are supplementary provenance; the raw
outputs stay on the team's Databricks Volume.

The job ran on driver 580.196.07 with torch 2.10.0+cu130, transformers 5.3.0,
and uv-managed CPython 3.12.16. Its `pip freeze` output is the reproduction's
plus the Cachet wheel (`cachet-kv` 0.3.1, SHA-256
`02e687d6b6032fc7274e9e80950db4676091e1db3daeadae63077442c52a4a2d`), with
SHA-256 `e1d79643fcfc4318b1acff9ea553e3b1b0ec43d3e0e3d56ce7d94816dd5ea7a7`.
