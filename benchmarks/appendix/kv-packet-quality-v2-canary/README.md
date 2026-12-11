# KV Packet Quality v2 Canary (Qwen3-4B)

Status: **pre-registered; runs pending.** This file fixes the protocol and the
decision rule before any GPU run. Results are added below them without changing
either.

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
