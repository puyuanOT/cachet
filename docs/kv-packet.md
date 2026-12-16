# KV Packet

KV Packet ([arXiv 2604.13226](https://arxiv.org/abs/2604.13226)) wraps each
independently cached document in trained header and trailer vectors so the
model can read documents whose KV was computed alone. Cachet reproduced the
upstream result in
[`benchmarks/appendix/kv-packet-upstream-reproduction/`](../benchmarks/appendix/kv-packet-upstream-reproduction/),
and the Transformers canary in
[`benchmarks/appendix/kv-packet-quality-v2-canary/`](../benchmarks/appendix/kv-packet-quality-v2-canary/)
showed upstream's adapters beating Vanilla KV under Quality v2 prompts. This
page is the serving contract for vLLM. SGLang support comes later.

## What A KV Packet Handoff Holds

- **Preamble segment.** The instructions and the `Documents:` header, cached
  alone at positions 0 onward without an adapter, as upstream treats its
  preamble.
- **One wrapped segment per document.** The KV of `[header vectors][document
  tokens][trailer vectors]`, computed alone at positions 0 onward with keys
  stored before RoPE. Upstream's Qwen3-4B adapters have 8 header and 8 trailer
  vectors.
- At injection the segments are assembled in order and every key is rotated to
  its absolute position, as for Vanilla KV. The question and the assistant-turn
  opener run live after the last trailer.

## Adapter Slots Are Prompt Tokens

Each adapter slot occupies one position in the prompt vLLM serves, filled with
a reserved placeholder token: `<|fim_pad|>` (id 151662) for Qwen3. A wrapped
segment's text is the placeholder string repeated for the header, the document
text, then the placeholder string repeated for the trailer.

- Qwen3's tokenizer maps the placeholder string to its single id wherever it
  appears, so the independently tokenized segments still compose to the served
  prompt's leading tokens. Handoff generation checks that composition before it
  writes an artifact, as for Vanilla KV.
- A segment's token count, payload rows, and token contract all cover its
  slots, placeholders included. Cachet's existing length, contiguity, and
  token-contract checks therefore hold unchanged.
- The generator computes the KV with the header and trailer vectors in place of
  the placeholders' embeddings, and rejects a segment whose own text tokenizes
  to the placeholder anywhere else.

## Artifact Identity

`ArtifactIdentity.adapter` is an optional `document_kv.adapter_identity.v1`
record with the adapter's digest (`kv_packet_adapter_digest`), its header and
trailer slot counts, the placeholder token id, the training-config digest, and
the upstream source file. Other methods omit it, so their artifact ids are
unchanged. The method config digest covers the same values, so artifacts built
with different adapters never share an id. Every segment of a KV Packet handoff,
preamble included, carries the same record, and Cachet rejects a handoff that
mixes adapters.

## Method Contract

`kv_packet` is runnable: pre-RoPE keys re-roped at injection, raw KV with no
runtime operations, the generator factory
`document_kv_cache.kv_packet:build_kv_packet_chunk_generator`, and a handoff
topology of one preamble segment plus one segment per document. Its reuse plan
requires complete prefix coverage. Engine validation and the live canary
passed in the [vLLM canary](../benchmarks/appendix/kv-packet-vllm-canary/), and
publication evidence passed in the
[BF16 Quality v2 run](../benchmarks/appendix/vllm-0300-bf16-quality-v2/), which
sealed Quality v2 reports of KV Packet and Vanilla KV on every protocol example.
There KV Packet beat Vanilla KV on every dataset but, like Vanilla, did not meet
the non-inferiority margin against full prefill on HotpotQA or MuSiQue. The
[BF16 latency run](../benchmarks/appendix/vllm-0300-bf16-latency/) measured its
median TTFT 3.68 to 6.89 times lower than full prefill's at concurrency 1 and
within 3% of Vanilla KV's at 16K and 32K prompts; with both methods on the same
nodes at 8K, it is 1.2% to 1.4% above Vanilla KV's
([same-node run](../benchmarks/appendix/vllm-0300-bf16-latency-8k-pairs/)), and
on an L40S, at 16K up to concurrency 4 and 32K up to concurrency 2, it is within
1.4% of Vanilla KV's
([L40S run](../benchmarks/appendix/vllm-0300-bf16-latency-l40s/)).

## Generating Artifacts

The registered factory, `build_kv_packet_chunk_generator`, loads the model from
the same `CACHET_TRANSFORMERS_*` variables as the Vanilla generator, plus:

| Variable | Meaning |
| --- | --- |
| `CACHET_KV_PACKET_ADAPTER_PATH` | Upstream adapter file holding `header`, `trailer`, and `train_config` |
| `CACHET_KV_PACKET_ADAPTER_SHA256` | Expected `kv_packet_adapter_digest`; the factory refuses other vectors |
| `CACHET_KV_PACKET_ADAPTER_SOURCE` | Provenance recorded in the adapter identity, such as `repository@commit:path` |
| `CACHET_KV_PACKET_PLACEHOLDER` | Placeholder string; optional |

The placeholder defaults to Qwen3's `<|fim_pad|>`. The factory checks that the
tokenizer maps it to one id. `generate_benchmark_handoff_bundles` with
`cache_method="kv_packet"` and `segment_per_document=True` writes the preamble
and wrapped document segments, and
`benchmark_served_prompt(example, wrap_document=generator.wrap_text)` returns
the prompt to serve with them.

Each manifest entry records the wrap as `document_wrap`: the placeholder and
the header and trailer slot counts, which generation checks reproduce the
generator's `wrap_text`. Enriched benchmark rows carry it as
`document_kv.document_wrap`, and the benchmark runner's KV Packet cache arm
posts the wrapped prompt. Its logical prompt, which arms are paired on, stays
the baseline's, and a KV Packet arm whose handoffs lack the wrap fails before
any request.

The vLLM release benchmark runs KV Packet with `--release-cache-method
kv_packet`, one upstream adapter, and the method config digest that adapter
produces (see the
[maintainer reference](release-ops/maintainer/benchmarks.md#vllm-release-benchmark)).

## vLLM Serving

Cachet normally injects only whole 16-token KV blocks and lets vLLM recompute
the rest of the cached prefix. For KV Packet that remainder usually contains the
last document's trailer slots, and vLLM would embed the placeholder token there
instead of the trained vectors. KV Packet therefore declares
`prefix_coverage="complete"`:

1. **The whole cached prefix is injected.** The provider reports every cached
   slot, through the last trailer, as matched. vLLM 0.30.0 allocates the final
   partial block (`allocate_external_computed_blocks` rounds up), the connector
   writes its first slots, and vLLM computes the rest of that block from the
   live tokens, as it does for a chunked prefill. The load starts at vLLM's
   block-aligned local prefix and ends at the end of the cached prefix.
2. **Placeholders appear only where the contracts put them.** A segment's tokens
   may hold the placeholder only as its full header and trailer runs, the live
   tokens may not hold it at all, and every segment's adapter record must name
   the same placeholder.
3. **Resumed requests are injected again.** When vLLM preempts a request it
   frees the blocks and later asks the connector again. A complete-coverage
   request is then matched and loaded again instead of being recomputed.
4. **Nothing falls back to recomputation.** `DOCUMENT_KV_PARTIAL_LOAD_FRACTION`
   below 1, a local prefix that is not block-aligned, a match that stops short of
   the cached prefix, or `kv_load_failure_policy="recompute"` raises an error.
   vLLM 0.30.0's default failure policy is `fail`.

vLLM's prefix cache stores the blocks the connector fills under their token ids,
placeholders included, and a later request with the same prefix and cache salt
reuses them. A request that sends the placeholder without a KV Packet handoff
would have vLLM compute placeholder embeddings and could cache wrong blocks
under the same salt. Serve KV Packet prompts under their own cache salt, as the
benchmarks do with per-request salts, and do not pass client-supplied
placeholder tokens through.

## Not Yet Covered

- **SGLang.** Its adapter rejects complete prefix coverage, so KV Packet
  handoffs for SGLang fail at generation. HiCache page matching needs its own
  boundary handling.
- **Adapters.** Cachet uses upstream's per-dataset adapters. Serving every
  dataset with one adapter would need training.
