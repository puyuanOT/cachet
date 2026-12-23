# Attuner

Attuner ([arXiv 2609.36722](https://arxiv.org/abs/2609.36722)) trains a rank-8
LoRA on the query projections so a model can read KV computed for each document
alone. Keys and values never pass through the adapter, so the cached documents
are exactly what the unmodified model computes. Cachet reproduced the paper's
Qwen3-4B result with the authors' code in
[`benchmarks/appendix/attuner-upstream-reproduction/`](../benchmarks/appendix/attuner-upstream-reproduction/),
whose position ablation chose to train Cachet's adapters on documents at their
true positions.
[`benchmarks/appendix/attuner-quality-v2-canary/`](../benchmarks/appendix/attuner-quality-v2-canary/)
trains adapters for Qwen3-4B-Instruct-2507 on Cachet's Quality v2 prompts; they
beat Vanilla KV there on HotpotQA and MuSiQue. This page is the serving contract
for vLLM. SGLang support comes later.

## What An Attuner Handoff Holds

An Attuner handoff is a Vanilla KV handoff: one segment per document, the system
prompt and the `Documents:` header riding on the first, each computed alone by
the base model with keys stored before RoPE and rotated to their absolute
positions at injection. The payload bytes are Vanilla KV's. Only the served
weights differ: the cache arm's engine serves the base checkpoint with the
adapter merged into its query projections, so the question, the assistant-turn
opener, and every decoded token run through the adapter. The full-prefill arm
serves the base model.

## Document Positions

By default the provider rotates each cached key to its true position in the prompt, as for
Vanilla KV, and the adapter must have been trained to read that. The paper's adapters are
trained on *local* positions instead: every document's keys count from the document's own
start. Merge such an adapter with `--document-positions segment_start`. The adapter's
identity then records it, and the provider rotates each segment's keys to positions counted
from that segment's start. The payload bytes are the same, and the question and everything
after it keep their true positions. In Cachet a segment also holds the text that rides on
its document, so the first document's positions include the system prompt before it.

## Artifact Identity

`ArtifactIdentity.adapter` holds a `document_kv.adapter_identity.v1` record of
kind `reader_lora`. It records the adapter file's SHA-256, the training-config
digest, the rank and alpha, the target modules and layers, the base model and
its revision, the merged checkpoint's digest (`merged_checkpoint_sha256`), and
the adapter's source. KV Packet's records are kind `prompt_slots` and omit the
kind, so their artifact ids are unchanged. The method config digest
(`attuner_method_config(adapter)`) covers the whole record, so Attuner artifacts
never share an id with Vanilla KV's, nor with another checkpoint's, although the
bytes match.

## Merged Checkpoints

```bash
python -m cachet.attuner merge \
  --base-dir BASE_SNAPSHOT --adapter-dir ADAPTER --output-dir MERGED \
  --base-model-id Qwen/Qwen3-4B-Instruct-2507 --base-model-revision REVISION \
  --source "where the adapter came from"
python -m cachet.attuner verify --checkpoint-dir MERGED --expected-sha256 DIGEST
```

`merge` reads the adapter as the training harness writes it (`adapter.pt` and
`adapter_config.json`). It adds `alpha / rank * B @ A` to each adapted layer's
`q_proj` weight in float32, stores the result in the weight's dtype, and copies
every other file of the base snapshot unchanged. It then writes
`cachet-reader-adapter.json`: the adapter record and the SHA-256 of every file
the checkpoint holds, whose canonical digest is the record's
`merged_checkpoint_sha256`. `verify` recomputes every file's digest. The merged
checkpoint is an ordinary Qwen3 checkpoint: vLLM loads its `q_proj` into the
fused QKV projection, and its KV layout is the base model's.

## Method Contract

`attuner` is runnable: Vanilla KV's pre-RoPE payloads and per-document topology,
raw KV with no runtime operations, the generator factory
`document_kv_cache.attuner:build_attuner_chunk_generator`, and an adapter of
kind `reader_lora`. Its reuse plan requires complete prefix coverage. With
Vanilla's block-aligned coverage, vLLM would recompute the last document's
final partial block through the merged weights with full attention, which is
not the KV the adapter was trained to read. Its upstream reproduction is
recorded, and engine validation and the live canary passed in the
[vLLM canary](../benchmarks/appendix/attuner-vllm-canary/): on one L40S every
Attuner load injected its whole cached prefix into the merged checkpoint its
artifacts name, and Attuner beat Vanilla KV by 0.170 exact match on HotpotQA and
0.060 on MuSiQue, within 0.005 of the
[Transformers canary](../benchmarks/appendix/attuner-quality-v2-canary/).
Its `publication_evidence` is `passed`, from the
[final comparison](../benchmarks/appendix/final-method-comparison/) on every
HotpotQA and MuSiQue protocol example: exact match 0.369 and 0.086, against 0.180
and 0.012 for Vanilla KV and 0.496 and 0.184 for full prefill, at Vanilla KV's
time to first token.

## Generating Artifacts

The registered factory, `build_attuner_chunk_generator`, loads the base model
from the same `CACHET_TRANSFORMERS_*` variables as the Vanilla generator, plus:

| Variable | Meaning |
| --- | --- |
| `CACHET_ATTUNER_CHECKPOINT` | Merged checkpoint directory; its sidecar names the adapter |
| `CACHET_ATTUNER_CHECKPOINT_SHA256` | Expected `merged_checkpoint_sha256`; the factory refuses other checkpoints |

The factory refuses a base model or revision other than the one the adapter
was trained on. `generate_benchmark_handoff_bundles` with
`cache_method="attuner"` and `segment_per_document=True` writes the same
segments as Vanilla KV under Attuner's identity.

The vLLM release benchmark runs Attuner with `--release-cache-method attuner`,
the merged checkpoint (`--release-attuner-checkpoint`, a directory on the node),
its digest (`--release-attuner-checkpoint-sha256`), and the method config digest
its adapter produces (see the
[maintainer reference](release-ops/maintainer/benchmarks.md#vllm-release-benchmark)).
The cache arm's vLLM server loads the merged checkpoint after every file is
checked against its sidecar. The baseline arm serves the base model.

## vLLM Serving

The provider reads `cachet-reader-adapter.json` from the directory vLLM serves
(`model_config.model`) and injects an artifact only if its adapter record equals
the sidecar's:

1. **Attuner artifacts need their checkpoint.** An artifact with a
   `reader_lora` adapter is refused when vLLM serves the base model or another
   merged checkpoint.
2. **A merged checkpoint reads only its own artifacts.** Vanilla KV, KV Packet,
   and other Attuner checkpoints' artifacts are refused while vLLM serves a
   merged checkpoint.
3. **The whole cached prefix is injected**, as for KV Packet: the provider
   matches every cached slot through the last document's final partial block,
   injects a preempted request again, and raises instead of leaving any cached
   slot to vLLM.

## Not Yet Covered

- **SGLang.** Its adapter rejects complete prefix coverage, so Attuner handoffs
  for SGLang fail at generation.
- **Prompts with one document.** Vanilla KV computes their only segment exactly
  as full prefill computes the prefix, so there is nothing for an adapter to
  correct; the canary trains none for NIAH and Biography.
