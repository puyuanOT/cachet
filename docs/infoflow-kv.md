# InfoFlow KV And CacheBlend

InfoFlow KV ([arXiv 2603.05353](https://arxiv.org/abs/2603.05353)) and
CacheBlend ([arXiv 2405.16444](https://arxiv.org/abs/2405.16444)) reuse Vanilla
KV's documents, each computed alone, and repair them per request: they choose 15%
of the cached tokens, compute those again with the whole context in view, and
overwrite their keys and values. Neither trains anything. They differ only in how
they choose the tokens. InfoFlow KV asks which tokens the question attends to
most; CacheBlend asks which tokens full context changes most. CacheBlend is here
as a reference for InfoFlow KV. This page is the serving contract for vLLM.

**Status.** Cachet did not reproduce InfoFlow KV's published result within its
[registered tolerance](../benchmarks/appendix/infoflow-kv-upstream-reproduction/). With
the authors' code on Qwen3-14B, InfoFlow KV beat plain reuse
on 2WikiMQA, HotpotQA, and MuSiQue, but its MuSiQue F1 came out 0.0395 above the paper's,
against a tolerance of 0.03, so `upstream_reproduction` is `not_reproduced`. CacheBlend's
published result was not tested.

In Cachet's [vLLM canary](../benchmarks/appendix/infoflow-kv-vllm-canary/), both methods'
recomputed KV matches what vLLM computes itself, and `engine_validation` is `passed` for
both. InfoFlow KV's pass rests on one condition that was changed after its results were
seen: it missed the registered one, the authors' code's answer on 90 of 100 examples, and
passes the replacement, the same scores.

| Mean score, 200 examples | Full prefill | Vanilla KV | InfoFlow KV | CacheBlend |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 0.520 | 0.205 | 0.380 | 0.220 |
| MuSiQue | 0.225 | 0.005 | 0.095 | 0.015 |

InfoFlow KV beat Vanilla KV on both datasets (`live_canary` is `passed`); CacheBlend beat
it on neither (`failed`). Recomputation costs most of the time that reuse saves on fast
GPUs: at 16K tokens on an L40S, InfoFlow KV's median time to first token was 1.05× faster
than full prefill's, against 1.84× for Vanilla KV. On an L4 at about 2.6K tokens it was
1.37× against 3.37×.

The [final comparison](../benchmarks/appendix/final-method-comparison/) measured both on
every Quality v2 example, and InfoFlow KV's `publication_evidence` is `passed`:

| Exact match, all examples | Full prefill | Vanilla KV | InfoFlow KV | CacheBlend |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA (7,405) | 0.496 | 0.180 | 0.364 | 0.232 |
| MuSiQue (2,417) | 0.184 | 0.012 | 0.097 | 0.031 |

With that many examples CacheBlend's smaller gains over Vanilla KV are clear too, but its
`live_canary` stays `failed`, so it has no publication evidence. With one request at a time
on an L40S, both are slower to the first token than full prefill at 8K tokens, 3% to 5% faster
at 16K, and 18% faster at 32K.

## What Runs, And When

The artifacts are Vanilla KV's: the same pre-RoPE payload bytes, one segment per
document, the same storage and cold loader. For each request, Cachet's vLLM
provider:

1. claims the cached prefix and injects it into vLLM's KV blocks, as for Vanilla
   KV;
2. runs the method's **selector** on the injected KV;
3. runs the **recomputer**: the selected tokens go through the model, and at each
   layer their new keys and values are written into the same blocks before they
   attend to the updated context up to themselves.

vLLM then prefills the rest of the prompt and decodes as usual. The two new steps
run inside `start_load_kv`, before vLLM's forward pass. They add no scheduler,
decode loop, or block manager, and vLLM's own code is unchanged.

## Fixed Configuration

| | InfoFlow KV (`infoflow_kv`) | CacheBlend (`cacheblend`) |
| --- | --- | --- |
| Recomputed | 15% of the cached tokens, rounded down | the same |
| Chosen by | the question's attention at layers 22–25: head-mean softmax weights, L2 over the question's tokens, mean over the layers | squared change of the layer-1 keys after a full layer-0 pass (LMCache's rule) |
| Eligible | all but the first segment, which nothing precedes, so its KV is already exact; it still counts toward the 15% base | every cached token |
| Recomputed layers | all | from layer 1; layer 0's KV depends only on the token itself |
| Prefix coverage | block-aligned, as Vanilla KV | the same |

The values are constants in `cachet.selective_recompute`. Each method's selector
and recomputer descriptors carry their digests in the `ReusePlan`, and
`selective_recompute_method_config(method)` puts them in the artifacts' method
config digest, so InfoFlow KV, CacheBlend, and Vanilla KV artifacts never share an
id although the bytes match.

### Higher ratios

`infoflow_kv_25`, `infoflow_kv_35`, and `infoflow_kv_50` are InfoFlow KV recomputing
25%, 35%, and 50% of the cached tokens. Everything else is as for `infoflow_kv`. Each is a
method of its own, with its own selector digest and artifact ids, so one server can serve
them side by side and none is taken for the published 15%. The paper gives no result for
them, and the validation above covers `infoflow_kv` only.

The question is the example's query alone, without the prompt template around it,
as in the InfoFlow KV authors' code. On a prompt with one document InfoFlow KV
recomputes nothing: its KV already equals full prefill's.

## Requests

InfoFlow KV requests must name the question:

```json
{"kv_transfer_params": {
  "document_kv.handoff_json": "...",
  "document_kv.question_token_ids": [3838, 374, "..."]
}}
```

`generate_benchmark_handoff_bundles` tokenizes each example's query with the
generator's tokenizer and writes the ids to the handoff manifest, and
`kv_transfer_params()` sends them. CacheBlend needs no question.

**Every request needs its own `cache_salt`.** Its recomputed KV depends on the
question and must not serve another request through vLLM's prefix cache. The
provider also refuses a request whose prefix vLLM's cache already holds.

## Requirements And Refusals

- **The Cachet plugin.** vLLM gives a KV connector its KV blocks but not its
  model. The `cachet` entry point in `vllm.general_plugins` remembers the model
  each worker loads. It is active when `cachet-kv` is installed in vLLM's
  environment and `VLLM_PLUGINS` is unset or includes `cachet`. Only the methods on
  this page use it.
- **Qwen3 on one GPU.** Other architectures, tensor and pipeline parallelism, a
  draft model, and RoPE scaling are refused when the first request loads. The code
  follows vLLM 0.30.0's Qwen3 modules and packed KV pages.
- **Whole loads.** A partial load (`DOCUMENT_KV_PARTIAL_LOAD_FRACTION` below 1) is
  refused.
- **Preemption.** A preempted request is loaded and recomputed again. Otherwise it
  would silently become full prefill.
- **Failures.** If selection or recomputation fails, the load fails with it.
- **SGLang.** Its adapter does not support selective recomputation, so handoffs
  for SGLang fail at generation.

Recomputation finishes a `layerwise` load before it starts, because it reads and
writes every layer, so that load no longer overlaps vLLM's forward pass. It runs
outside vLLM's token budget and CUDA graphs, and delays every request scheduled in
the same step.

## Telemetry And Gates

Each recomputation appends a `document_kv.vllm_native_provider_recompute.v1`
record to the provider's telemetry file: the method, the artifact id, both
descriptors, the context, eligible, and recomputed token counts, the recomputed
positions, and the time taken. The time covers the GPU's work only under
`DOCUMENT_KV_PROFILE_STAGES=1`; otherwise the GPU may still be finishing.

The vLLM release benchmark runs either method with
`--release-cache-method infoflow_kv` or `cacheblend`, and fails unless every cache
request recomputed its tokens once for each load, with the method's own selection
and count.

## Generating Artifacts

The registered factories, `build_infoflow_kv_chunk_generator` and
`build_cacheblend_chunk_generator` in `cachet.selective_recompute`, read the same
`CACHET_TRANSFORMERS_*` variables as the Vanilla generator and write the same
payloads under the method's own identity.
