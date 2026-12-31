# Benchmarks

Maintainer reference for the V1 benchmark contract: handoff generation,
command plans, dataset preparation, the OpenAI-compatible runner, experimental
cold-load strategies, and the storage-reader benchmark. Published results live
in [`benchmarks/README.md`](../../../benchmarks/README.md); what may be
committed as evidence is defined in
[`../../evidence-policy.md`](../../evidence-policy.md).
Running these commands as Databricks jobs is covered in
[`databricks.md`](databricks.md), and validating their outputs in
[`release-and-governance.md`](release-and-governance.md).

## Benchmark Contract

- The V1 surface targets Biography, HotpotQA, MuSiQue, and NIAH with Qwen3 4B
  Instruct, and compares document KV-cache reuse against the no-cache
  `baseline_prefill` arm.
- `aws-g6-l4` (plain AWS `g6.8xlarge`) is the default and release target.
  `aws-g5-a10g` (`g5.8xlarge`) is an explicit non-default compatibility target.
  `aws-g6e-l40s` (`g6e.8xlarge`) is an explicit non-default target for
  appendix measurements on a larger GPU; it is not release evidence.
- The published tables in `benchmarks/README.md` are rendered from sealed
  appendix records; `python benchmarks/verify_sealed_records.py` checks them.
  Do not hand-edit sealed records or the governed README regions, and add a new
  appendix folder only after sanitized evidence passes the publication gate.
- Provider-backed SGLang probes are integration checks. They do not populate a
  latency or score table, and the Q8 pre-RoPE SGLang serving path stays
  explicitly unsupported.
- The package does not own model execution. Databricks jobs, vLLM or SGLang
  adapters, or local harnesses provide `BenchmarkEngine` implementations;
  Cachet keeps dataset parsing, prompt pairing, error capture, summaries, and
  baseline comparison consistent. Per-module responsibilities are listed in
  [`src/document_kv_cache/README.md`](../../../src/document_kv_cache/README.md).
- `evaluate_v1_benchmark_evidence` marks a report release-evaluable only when
  all four datasets, only the expected baseline and cache arms, comparisons
  with speedups and quality deltas, successful latency measurements, and
  quality rates are present. Single-dataset smoke runs are allowed but report
  `v1_evidence.ok` as false.
- Every benchmark path uses the Quality v2 answer-quality protocol
  (`cachet.quality_v2`): one Qwen3 chat user turn per request (prompt template
  `v3-qwen3-chat-final-answer`), decoding at temperature 0 for up to 256 tokens,
  the tolerant `<final_answer>` parser, and the scorer that
  `quality_v2_scorer_registry()` registers for each dataset. The runner,
  handoff generation, command plans, smoke runners, and Databricks job helpers
  default to it. Release evidence re-scores every measurement's output with
  its dataset's Quality v2 scorer and rejects measurements that declare another
  scorer or carry scores or labels that re-scoring does not reproduce.
  Strict whole-output `<final_answer>` compliance is only a format metric.
- Quality v2 is a library API with no packaged CLI: besides the prompts,
  parser, and scorers it supplies the NIAH builder and the report and
  README-region validators. The job runner that executed the sealed campaign is
  preserved at the `vllm-0300-campaign-archive` tag.

For servers exposing the OpenAI-compatible completions API, use the
stdlib-only `OpenAICompatibleCompletionEngine`. It posts the full logical
prompt by default, which is correct for ordinary vLLM/SGLang servers, native
vLLM connector scheduling, and platform-managed prefix caching. Set
`prompt_text_mode="runtime"` only when the endpoint is a KV-aware adapter or
proxy that binds the cached prefix out of band and expects only the runtime
suffix. Streaming responses provide TTFT; non-streaming responses report TTFT
equal to total completion latency.

## Handoff Bundles

`cachet-benchmark-handoff-bundles` generates per-example handoff JSON and
payload files from prepared rows through a caller-supplied
`KVChunkGenerator` factory whose payload geometry matches the model layout.
Cachet does not ship a fake benchmark generator.

- For Vanilla generation in a Transformers environment, use
  `document_kv_cache.transformers_generator:build_pre_rope_transformers_kv_chunk_generator`
  with `--cache-method vanilla_prefill --segment-per-document`. For the
  monolithic full-prefix control, use
  `build_post_rope_transformers_kv_chunk_generator` and omit those two options.
- Use a floating KV dtype such as `--dtype bfloat16` for model-produced
  payloads.
- Set `CACHET_TRANSFORMERS_TRUST_REMOTE_CODE=true` only for model repositories
  that require custom Transformers code. The generator expects Hugging Face
  head-major cache tensors; token-major runtimes can set
  `CACHET_TRANSFORMERS_CACHE_AXIS_ORDER=token_major`.
- The CLI derives the default `qwen3:4b-instruct` layout from the built-in
  profile. Custom models pass `--layout-version`, `--dtype`, `--num-layers`,
  `--block-size`, and `--bytes-per-token`, plus `--num-query-heads`,
  `--num-kv-heads`, `--head-size`, `--kv-stride-bytes`, `--shares-kv-storage`,
  and `--storage-layout` when the adapter needs attention geometry.
- `--artifact-identity-output-json` writes the generated artifact's
  `ArtifactIdentity`, the input publication gating takes as
  `--artifact-identity-json`.
- `--payload-chunk-checksums` records the `payload_chunk_checksum` that the
  `parallel` and `layerwise` [cold-load strategies](#cold-load-strategies-experimental)
  require (vLLM only). Handoffs without it are unchanged.

```bash
CACHET_TRANSFORMERS_MODEL_ID=Qwen/Qwen3-4B-Instruct-2507 \
CACHET_TRANSFORMERS_DEVICE=cuda \
cachet-benchmark-handoff-bundles \
  --input-jsonl /data/v1-prepared/biography.jsonl \
  --output-dir /Volumes/catalog/schema/volume/cachet/handoffs \
  --output-manifest-json /data/handoffs/biography-manifest.json \
  --generator-factory document_kv_cache.transformers_generator:build_pre_rope_transformers_kv_chunk_generator \
  --cache-method vanilla_prefill \
  --segment-per-document \
  --dtype bfloat16
```

For SGLang prepared runs, add `--backend sglang --sglang-hicache-page-size 16`
to write `document_kv.sglang_hicache_page_keys` into the manifest in the same
pass. The generator must expose the tokenizer used for the cached prefix. The
page size must match the KV layout block size, keys are emitted only for full
payload pages, and they match the Quality v2 cache prefix sent as completion
text; run the prepared SGLang path with `--live-check-request-mode completion`,
or supply page keys for the chat-template-rendered prefix through the manifest
template when it uses chat request mode.

When handoff JSON files already exist, build the closed manifest the benchmark
plan consumes. The template supports `{dataset}` and `{example_id}`, and every
referenced handoff is validated before the manifest is written. For SGLang, add
`--sglang-hicache-page-keys-json-template` pointing at per-example JSON arrays
(or objects containing `document_kv.sglang_hicache_page_keys`) holding the
exact HiCache page-hash chain for the cached prefix.

```bash
cachet-benchmark-handoff-manifest \
  --input-jsonl /data/v1-prepared/biography.jsonl \
  --handoff-json-template '/Volumes/catalog/schema/volume/cachet/handoffs/{dataset}/{example_id}.handoff.json' \
  --expected-backend vllm \
  --output-json /data/handoffs/biography-manifest.json
```

## Benchmark Plan

To run the V1 benchmark contract against existing OpenAI-compatible vLLM or
SGLang servers, generate a reproducible command plan for all four datasets. The
plan-level generator below is the monolithic full-prefix control; to generate
Vanilla handoffs in the plan, use the pre-RoPE factory with
`--benchmark-handoff-cache-method vanilla_prefill --benchmark-handoff-segment-per-document`:

```bash
python -m document_kv_cache.benchmark_plan \
  --raw-dataset biography=/raw/biography.jsonl \
  --raw-dataset hotpotqa=/raw/hotpotqa.jsonl \
  --raw-dataset musique=/raw/musique.jsonl \
  --raw-dataset niah=/raw/niah.jsonl \
  --prepared-dir /data/v1-prepared \
  --benchmark-handoff-manifest-json biography=/data/handoffs/biography-manifest.json \
  --benchmark-handoff-manifest-json hotpotqa=/data/handoffs/hotpotqa-manifest.json \
  --benchmark-handoff-manifest-json musique=/data/handoffs/musique-manifest.json \
  --benchmark-handoff-manifest-json niah=/data/handoffs/niah-manifest.json \
  --benchmark-handoff-generator-factory document_kv_cache.transformers_generator:build_post_rope_transformers_kv_chunk_generator \
  --benchmark-handoff-dtype bfloat16 \
  --benchmark-handoff-output-dir /data/handoffs/generated \
  --base-url http://localhost:8000 \
  --storage-benchmark-workspace-dir /local_disk0/cachet-storage-benchmark \
  --storage-benchmark-uc-volume-root /Volumes/catalog/schema/volume/cachet-storage-benchmark \
  --engine-probe-handoff-json vllm=/data/vllm-handoff.json \
  --engine-probe-output-json vllm=/data/vllm-engine-probe.json \
  --engine-probe-actions-output-json vllm=/data/vllm-connector-actions.json \
  --engine-probe-native-probe-factories-output-json vllm=/data/vllm-native-probe-factories.json \
  --engine-probe-handoff-json sglang=/data/sglang-handoff.json \
  --engine-probe-output-json sglang=/data/sglang-engine-probe.json \
  --engine-probe-actions-output-json sglang=/data/sglang-connector-actions.json \
  --engine-probe-native-probe-factories-output-json sglang=/data/sglang-native-probe-factories.json \
  --engine-probe-sglang-runtime-preflight-output-json sglang=/data/sglang-runtime-preflight.json \
  --engine-probe-sglang-runtime-preflight-launch-config-json sglang=/data/engine-launch-configs/sglang-launch-config.json \
  --engine-probe-vllm-runtime-preflight-output-json vllm=/data/vllm-runtime-preflight.json \
  --engine-probe-vllm-runtime-preflight-layer-names-json vllm=/data/vllm-layer-names.json \
  --engine-probe-native-delegate-factory vllm=vllm_kv_injection.probe:build_native_connector_probe \
  --engine-probe-native-delegate-factory sglang=sglang_kv_injection.probe:build_native_connector_probe \
  --engine-probe-metadata vllm=vllm_kv_injection.connector_factory=vllm_kv_injection.probe:build_document_kv_native_probe_connector \
  --engine-probe-metadata sglang=sglang_kv_injection.connector_factory=sglang_kv_injection.probe:build_document_kv_hicache_probe_connector \
  --engine-probe-use-builtin-factories \
  --evidence-policy publication \
  --release-evidence-output-json /data/release-evidence.json \
  --release-preflight-output-json /data/release-inputs.json \
  --release-bundle-output-dir /data/cachet-release-bundle \
  --release-bundle-output-json /data/release-bundle-manifest.json \
  --release-bundle-databricks-run-status-json /data/databricks-run-status-benchmark.json \
  --release-bundle-databricks-run-status-json /data/databricks-run-status-storage.json \
  --release-bundle-databricks-run-status-json /data/databricks-run-status-vllm-engine-probe.json \
  --release-bundle-databricks-run-status-json /data/databricks-run-status-sglang-engine-probe.json \
  --release-bundle-package-wheel /data/dist/cachet_kv-0.3.1-py3-none-any.whl \
  --release-bundle-compatibility-benchmark-json /data/g5-v1-results.json \
  --release-bundle-pr-evidence-json /data/pr-evidence.json \
  --github-governance-output-json /data/github-governance.json \
  --repository-hygiene-output-json /data/repository-hygiene.json \
  --native-probe-factories-output-json /data/native-probe-factories.json \
  --engine-launch-config-output-dir /data/engine-launch-configs \
  --engine-probe-targets-output-json /data/engine-probe-targets.json \
  --engine-probe-targets-release-safe \
  --plan-output-json /data/v1-plan.json \
  --plan-output-sh /data/run-v1-benchmark.sh
```

- The generated script runs `dataset_prep` for each raw file, generates
  handoff bundles when `--benchmark-handoff-generator-factory` is set, enriches
  datasets with handoffs through `document_kv_cache.benchmark_handoffs`, and
  then runs `benchmark_runner`. Enriched inputs default to
  `<prepared-dir>/<dataset>.handoffs.jsonl` unless
  `--benchmark-handoff-output-jsonl DATASET=PATH` is set. Generated bundles
  also write `<handoff-output-dir>/<dataset>-artifact-identity.json`, which the
  runner receives as `--artifact-identity-json`; resolved
  `--model-revision`, `--tokenizer-id`, `--tokenizer-revision`, and
  `--benchmark-handoff-generator-version` values are stamped into those
  identities.
- `--isolated-arm-jobs` (requires `--runtime-id`) replaces the single runner
  command with one `run-benchmark-<arm>` command per arm, each writing a
  one-arm record to `<benchmark-output>.<arm>.json` under runtime id
  `<runtime-id>:<arm>`, then a `merge-benchmark-arms` command that runs
  `benchmark_runner merge-isolated` to produce the combined record and
  evidence gate. This is the `separate_process_or_job` isolation the
  publication policy accepts. Like `benchmark_runner --output-json`, the merged
  record keeps raw answers and outputs because release evidence re-scores them;
  `merge-isolated --sanitize-evidence` writes the sanitized form instead. Each arm needs its own serving process: the
  executor's `command_context` hook (used by the vLLM release benchmark below)
  starts and stops one per arm command, and any other caller must do the same.
- `--cache-state-attestation-json` accepts attestation JSON, vLLM telemetry
  JSON, or the vLLM provider's telemetry `.jsonl` log; only
  `document_kv.vllm_native_provider_load.v1` lines are read from a log. Cold
  latency claims need one attestation per cache request.
- `--storage-benchmark-workspace-dir` appends a storage-reader benchmark on the
  same node; the Unity Catalog reader is added only when
  `--storage-benchmark-uc-volume-root` points at a real UC Volume. Output goes
  to `<prepared-dir>/<suite-id>-storage-benchmark.json` unless
  `--storage-benchmark-output-json` is set.
- Backend-keyed `--engine-probe-*` options append native
  `document_kv_cache.engine_probe` commands, and release evidence consumes
  their outputs. Planned probes consumed by release evidence must include
  `--engine-probe-actions-output-json` for each backend and cannot use the
  debug-only `--engine-probe-engine-version` or
  `--allow-non-native-engine-probe`. If native probe and connector-action
  records already exist, skip the planned probe flags and pass them directly
  with repeatable `--release-engine-probe-json` and
  `--release-engine-actions-json`.
- `--engine-probe-use-builtin-factories` fills missing factories with the
  package-owned vLLM/SGLang paths; pass
  `--engine-probe-factory BACKEND=MODULE:CALLABLE` for a downstream adapter.
- The native delegate factories and connector metadata make each target
  provider-backed, so the Databricks probe job installs that backend's pinned
  runtime (the patched vLLM wheel, `sglang==0.5.10.post1`). Without them a
  release-safe target file still validates, but its probe tasks install no
  engine to probe.
- `--engine-probe-fixture-output-dir BACKEND=DIR` first writes a deterministic
  Qwen3 V1 probe fixture; when `--engine-probe-handoff-json` is omitted for that
  backend, the handoff is `DIR/qwen3-v1-fixture.handoff.json` and the actions
  sidecar defaults to `DIR/qwen3-v1-fixture.actions.json`. Select the payload
  format with `--engine-probe-fixture-payload-mode BACKEND=merged|segmented`;
  built-in factories default to `merged`.
- `--github-governance-output-json`, `--repository-hygiene-output-json`,
  `--native-probe-factories-output-json`, `--release-preflight-output-json`,
  and `--engine-launch-config-output-dir` generate those sidecars inside the
  plan, and a planned release bundle includes them automatically. Use the
  matching `--release-bundle-*` input flag only for sidecars produced outside
  the plan. Explicit `--release-bundle-engine-launch-config-json` paths must
  match the generated launch configs when both are given.
- `--engine-probe-targets-output-json` writes a
  `document_kv.engine_probe_targets.v1` file for the Databricks engine-probe
  job. `--engine-probe-targets-release-safe` requires exactly one native vLLM
  probe and one native SGLang probe, rejects debug-only probe settings, and
  carries each backend's `actions_output_json` path so the probe jobs write the
  sidecars release evidence needs. The remaining per-target requirements are in
  [`databricks.md`](databricks.md#engine-probe-jobs).
- With release-evidence flags, the plan appends
  `document_kv_cache.release_evidence` last; `--release-bundle-output-dir`
  appends `document_kv_cache.release_bundle` after it. Both receive the
  benchmark's evidence gate as `--benchmark-evidence-gate-json`, written to
  `--evidence-gate-output-json` (default
  `<prepared-dir>/<suite-id>-evidence-gate.json`).
- The plan executor treats plan JSON as a closed schema and rejects unknown
  top-level or per-command keys before running anything. It writes
  `plan-execution.json` only after the planned commands finish, and the
  planner has no input for the dependency freshness sidecar, so build the
  final strict bundle as a separate `cachet-release-bundle --require-complete-v1`
  command (see [Release Bundle](release-and-governance.md#release-bundle)).

### vLLM Release Benchmark

`cachet-vllm-smoke --release-raw-dataset DATASET=PATH` (repeat for all four V1
datasets) runs the release benchmark as a plan on one GPU node:

1. It writes `release-benchmark-plan.json`, which prepares the raw rows,
   generates Vanilla handoffs (`vanilla_prefill`, one segment per document,
   bfloat16, Qwen3 revision `cdbee75f17c01a7cc42f958dc650907174af0554`, each
   with its `payload_chunk_checksum`) under
   `<local-root>/<benchmark-id>/handoffs`, and attaches them. It then builds
   the sidecar and layer-major copy of each payload that the `layerwise`
   cold-load strategy reads (see
   [Cold-Load Strategies](#cold-load-strategies-experimental)).
2. Each arm runs against a fresh vLLM server: `baseline_prefill` with a unique
   prefix-cache salt per request, and the cache arm with the payload cache
   disabled. Before it sends each cache request, warmups included, the runner
   drops the request's payload files from the page cache
   (`--evict-page-cache-before-requests`).
   That is outside the request's latency timings, though still inside the
   arm's execution window and its aggregate throughput. The server runs with
   `DOCUMENT_KV_EVICT_PAGE_CACHE=external`, so the provider evicts nothing
   itself and attests a load as a cold read in its telemetry log only when none
   of the payload's pages are resident as the read begins. The server also
   loads every payload in full with `layerwise` and 8 readers, whatever the
   job's environment sets.
3. The merged record is gated under the publication policy for the `latency`
   measurement scope, with every cache request cold-attested.
4. It writes `release-plan-execution.json` with the plan's `plan_source`, the
   plan-execution record the strict release bundle requires.

`layerwise` with 8 readers loaded fastest in the L4 cold-start canary (see
[Cold-Load Strategies](#cold-load-strategies-experimental)); the vLLM
provider's own default stays `serial`, which needs no chunk checksums or
sidecars. `--release-cold-load-strategy` declares
another strategy for comparison runs, and `--release-cold-load-readers` sets
`DOCUMENT_KV_COLD_LOAD_READERS` for `pipelined`, `parallel` and `layerwise`
(default 8). The plan builds sidecars only for `parallel` and `layerwise`, and
layer-major copies only for `layerwise`. The release metadata records the
strategy and readers. Each layer-major copy is as large as its payload (see the
disk sizing below). `parallel` and `layerwise` loads verify every chunk with
BLAKE3, which costs the readers less CPU time than SHA-256;
`--release-chunk-digest sha256` uses SHA-256 instead. The handoffs, sidecars, load telemetry, and release
metadata name the digest, and the run fails if a load verified another one.
`--release-kv-scale-table PATH --release-kv-scale-table-sha256 DIGEST` stores and
loads one byte per KV number instead of bf16, for every method the job serves; see
[One-Byte Payloads](../../native-engine-integration.md#one-byte-payloads).

The run fails if any planned command fails, the merged evidence gate is not
ok, or a successful cache load used a strategy or reader count other than the
declared one. The provider falls back to `serial` for a load the strategy does
not apply to, such as one with an inline payload. A `parallel` or `layerwise`
load whose sidecar or chunk checksum is missing fails instead, and the gate
requires every cache request to attest one successful load. The
gate covers only the `latency` measurement scope, and it checks that
the latency evidence is complete, arm-isolated, and cold-read attested, not
that the cache arm is faster.

`--release-payload-residency resident` measures loads from host RAM instead.
The runner skips eviction and, with `--warm-page-cache-before-requests`, reads
the file every cache request loads (its layer-major copy, when it has one) into
the page cache before the first request, then re-reads a request's file before
sending it if `mincore` finds a page missing, outside the request's timings. The
plan declares the `page_cache_resident` cache state, and the gate then requires
every cache request to attest one full load that found all of its file's pages
resident, from the residency the provider records under
`DOCUMENT_KV_EVICT_PAGE_CACHE=external`. The release metadata records
`payload_residency: resident` and `page_cache_eviction: none`. Such runs are not
cold release evidence. The
[L40S resident-payload run](../../../benchmarks/appendix/vllm-0300-l40s-resident-payloads/)
compares both modes on one node.

The table gives the cache arm's median TTFT speedup (baseline median TTFT
divided by cache-arm median TTFT; below 1× the cache arm is slower) in the 0.3.0
and 0.3.1 release runs: 54 rows per dataset, one request at a time, unquantized
model weights, BF16 handoffs, and every cache load a cold-attested read from
local disk inside the request's TTFT. Their records are in each release's strict
release bundle, not under `benchmarks/`. The releases differ in two settings, so
this is not a one-variable comparison: 0.3.0 loaded with `serial` and timed a
page-cache eviction inside each load, which a production cold start does not pay
(see [Cold-Load Strategies](#cold-load-strategies-experimental)), and 0.3.1
loads with `layerwise` and 8 readers and evicts before each request, outside its
timings. With 18 rows in each NIAH length cell, the NIAH medians are those of
the 16K-token cell.

| Dataset | Prompt tokens, mean (range) | L4 TTFT speedup, 0.3.0 | L4, 0.3.1 | A10G, 0.3.0 | A10G, 0.3.1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Biography | 379 | 0.66× | 0.99× | 0.71× | 1.00× |
| HotpotQA | 2,838 | 0.83× | 3.24× | 0.72× | 2.35× |
| MuSiQue | 2,924 | 0.84× | 3.25× | 0.71× | 2.24× |
| NIAH | 19,045 (8,004–32,759) | 1.22× | 5.30× | 1.03× | 3.89× |

On L4, median TTFT at the Biography, HotpotQA, and MuSiQue lengths was
0.09–0.51 s for baseline prefill, 0.09–0.16 s for the 0.3.1 cache arm, and
0.14–0.62 s for the 0.3.0 cache arm. The 95% bootstrap interval of Biography's
paired median speedup on L4 (0.98×–1.03×) includes 1×. On the 32K-token NIAH
cell the 0.3.1 cache arm's median TTFT was 1.48 s against 10.80 s for prefill;
the median 4.82 GB load took 1.36 s, about the 3.5–3.6 GB/s parallel read rate
the [L4 canary](#l4-results) measured on the same `g6.8xlarge` node type. The
table reports TTFT only. The cache arm's answers differ from prefill's (see
answer quality below): on MuSiQue they averaged 123.6 completion tokens against
23.7 on L4, so the cache arm's median time to completion there was about four
times prefill's. Loading with `layerwise` changed no answer: on both GPUs, every
request in the 0.3.1 runs returned the same text as in the 0.3.0 runs, in both
arms.

The 0.3.1 NIAH cells on L4 (4.06× at 8K, 5.30× at 16K, and 7.32× at 32K tokens)
exceed the concurrency-1 TTFT speedups of the campaign in
[`benchmarks/README.md`](../../../benchmarks/README.md) at 8K and 16K tokens
and come close at 32K (geometric means of 2.7×, 4.2×, and 7.5×; 1.2×–7.5×
across concurrency 1–4). The campaign used length-controlled prompts built from
the same four datasets, `serial` loads, bitsandbytes 4-bit weights, and Q8
payloads. Its baseline was slower: at 16K tokens and concurrency 1, campaign
prefill took a 7.53 s median to a first token, against 3.90 s for NIAH on L4
here (median prompt 16,316 tokens). In that
campaign, BF16 payloads also reached a first token at 0.54× the speed of Q8
(16K tokens, concurrency 4).

Answer quality is reported from the
sealed [Quality v2 report](../../../benchmarks/appendix/vllm-0300-quality-v2/README.md),
where Vanilla does not meet answer-quality non-inferiority on HotpotQA or
MuSiQue. `--max-model-len` defaults to 40960 so the 32K-token NIAH cell fits.
The vLLM provider copies each cache request's payload to the GPU in one piece,
outside vLLM's memory budget (about 4.5 GiB for a 32K-token NIAH document), so
release runs default to `--gpu-memory-utilization 0.70`, which 24 GB GPUs (L4,
A10G) need; at 0.80 that copy runs out of GPU memory. Each dataset's prompts are
checked against the context budget before its handoffs are generated. Handoffs
are stored twice (build shard and per-request payload), at about 147 KB per
token for Qwen3 4B in bfloat16, and `layerwise` adds a layer-major copy of each
payload. The default `--release-limit-per-dataset 54` takes the first 54 rows of
each staged dataset (six per NIAH cell), about 1.35 million document tokens and
199 GB per copy, so a release run writes about 600 GB to `/local_disk0`, which
had 772 GB free on an L4 node; full datasets do not fit.
`--release-limit-per-dataset`, `--release-warmups`,
`--release-model-revision`, and `--release-generator-factory` adjust the plan.

`--release-cache-method kv_packet` runs [KV Packet](../../kv-packet.md) instead
of Vanilla, through `cachet-vllm-smoke` or the Databricks job. It needs the
upstream adapter file (`--release-kv-packet-adapter-path`), the
`kv_packet_adapter_digest` of its vectors (`--release-kv-packet-adapter-sha256`),
its provenance (`--release-kv-packet-adapter-source`), and
`--release-method-config-digest`: the digest of
`kv_packet_method_config(adapter_identity)` that the cache arm declares. The
publication gate requires every artifact to carry the arm's method config
digest, and the run fails right after a dataset's generation if they differ.
Each upstream adapter belongs to one dataset, so a KV Packet run names only that
dataset's `--release-raw-dataset`; release runs accept any subset of the four
datasets, while strict release bundles still require all four.

`--release-cache-method attuner` runs [Attuner](../../attuner.md). It needs the
merged checkpoint directory on the node (`--release-attuner-checkpoint`), its
`merged_checkpoint_sha256` (`--release-attuner-checkpoint-sha256`), and
`--release-method-config-digest`: the digest of `attuner_method_config(adapter)`.
The cache arm's vLLM server loads the merged checkpoint, after every file is
checked against its sidecar, while the baseline arm serves the base model.

`--release-cache-method infoflow_kv` and `cacheblend` run
[selective recomputation](../../infoflow-kv.md). They need no further options:
each has one fixed configuration, whose digest the release fills in. Besides the
publication gate, the run fails unless every cache request recomputed its tokens
once for each load, as the provider's telemetry records.

One job can serve several cache methods on the same node. Each
`--release-further-arm-json` names another method and that method's own fields, such
as `{"cache_method": "infoflow_kv"}`. The full-prefill arm runs once per concurrency
level, in the first method's pass, and every method's record is merged with it and
gated on its own, in files that carry the method's name
(`v1-benchmark-infoflow_kv.json`). Attuner, InfoFlow KV, and CacheBlend store Vanilla
KV's bytes, so their handoffs are derived from Vanilla KV's over the same payload
files (`python -m cachet.benchmark_handoff_derivation`): they must follow Vanilla KV
before any method with its own payloads. Such a method, like KV Packet, generates
them after the earlier ones are deleted, so the node holds one set at a time. The job stops at the first method that fails.

Latency runs at several concurrency levels pass
`--release-request-parallelism 1,2,4`. The handoffs are generated once, then
each arm runs once per level on a fresh vLLM server, with closed-loop clients
at that concurrency. Each level writes its own plan, records, telemetry, and
gate with a `-c<level>` suffix, such as `v1-benchmark-c2.json`, and must pass its
gate. Requests are interleaved across examples whenever a run has more than one
level or more than one `--benchmark-repeats`: a request that reads the payload
the previous request just read can find a few of its pages still resident after
eviction, which fails its cold attestation. `--max-num-seqs` must cover the
highest level. `--release-force-output-length` sends `ignore_eos` so every
response emits exactly `--max-tokens` tokens, and `--release-input-tokens-target`
makes the gate require every logical prompt to have that many tokens. On a
24 GB GPU in bfloat16, vLLM's KV cache holds about 54,600 tokens at
`--gpu-memory-utilization 0.70`, and each concurrent cache request stages its
payload outside that budget. So 8K prompts fit four concurrent requests, 16K
prompts two, and 32K prompts one.

## Dataset Prep And Runner

NIAH has no raw source file. Stage it, together with the other three datasets,
from the public HotpotQA, MuSiQue, and WikiBio sources:

```bash
python -m cachet.benchmark_dataset_sources --output-dir /data/raw
```

The NIAH grid comes from `build_quality_v2_niah_records` over every HotpotQA,
then MuSiQue, source paragraph in file order, with prompt tokens counted by the
Qwen3 tokenizer at revision `cdbee75f17c01a7cc42f958dc650907174af0554`.
Staging needs `pyarrow` and `transformers`, plus `huggingface_hub` unless
`--hotpotqa-parquet`, `--musique-jsonl`, and `--wikibio-zip` point at local
copies. `dataset-source-metadata.json` records the builder, seed, and token
counter. The staged `biography.jsonl`, `hotpotqa.jsonl`, `musique.jsonl`, and
`niah.jsonl` files are valid `--input-jsonl` and plan `--raw-dataset` inputs.

Staging the default sources (`hotpotqa/hotpot_qa` distractor validation and
`voidful/MuSiQue` `musique_ans_v1.0_dev.jsonl`) with the pinned tokenizer
reproduces the sealed Quality v2 NIAH input: `niah.jsonl` has SHA-256
`d6c2c9d988e1417c1434cc565602a4b2c4334f87808e96e7eed98caad69f2c39`, as listed
in the [Quality v2 appendix](../../../benchmarks/appendix/vllm-0300-quality-v2/README.md)
(verified with `transformers` 5.12.1).

Convert a single raw dataset without a plan:

```bash
python -m cachet.dataset_prep \
  --dataset hotpotqa \
  --input-jsonl /data/raw_hotpotqa.jsonl \
  --output-jsonl /data/hotpotqa.jsonl
```

Malformed rows fail with the physical JSONL line number. Then run the
benchmark directly or execute the generated plan script:

```bash
python -m document_kv_cache.benchmark_runner \
  --dataset biography=/data/biography.jsonl \
  --dataset hotpotqa=/data/hotpotqa.jsonl \
  --dataset musique=/data/musique.jsonl \
  --dataset niah=/data/niah.jsonl \
  --base-url http://localhost:8000 \
  --model-id qwen3:4b-instruct \
  --hardware-target aws-g6-l4 \
  --output-json v1-results.json
```

- With the default `/v1/completions` endpoint, `--base-url` may be a server
  root or an OpenAI-style `/v1` base. Custom `--endpoint` and
  `--cache-endpoint` values are appended to the exact base URL.
- Both arms post the full logical prompt by default. Add `--cache-base-url` and
  `--cache-runtime-prompt` only when that cache endpoint is a KV-aware adapter
  or proxy that binds the cached prefix out of band.
- `--max-tokens` defaults to the Quality v2 budget of 256 and `--temperature`
  to 0.

## Cold-Load Strategies (Experimental)

The vLLM provider can load cold payloads with experimental strategies, selected
by `DOCUMENT_KV_COLD_LOAD_STRATEGY` in the vLLM server environment. They are
off by default. From 0.3.1 the release benchmark loads with `layerwise` and 8
readers (see [vLLM Release Benchmark](#vllm-release-benchmark)); the 0.3.0
release runs and the campaign in
[`benchmarks/README.md`](../../../benchmarks/README.md) used `serial`.
A strategy applies only to merged, raw-KV, token-major payloads read from a
local path with the payload cache disabled; other loads keep the serial path.

| Strategy | What it does |
| --- | --- |
| `serial` (default) | Memory-maps the payload, verifies its SHA-256 on one thread (which also faults every page in from disk), copies it to the GPU, then re-RoPEs and injects each layer. |
| `split` | `serial`, but reads the whole file before hashing it, so telemetry separates read time from hash time. Diagnostic only. |
| `pipelined` | One reader thread fills pinned 16 MiB chunks, with up to `2 × DOCUMENT_KV_COLD_LOAD_READERS + 2` in flight; the loading thread hashes them in order against the handoff checksum and copies each to the GPU on a side stream. |
| `parallel` | `DOCUMENT_KV_COLD_LOAD_READERS` threads (default 4) read chunks and verify each against its digest in the payload's sidecar. |
| `layerwise` | `parallel` over a layer-major copy of the payload. A loader thread injects each layer as it arrives, and vLLM's `wait_for_layer_load` holds each attention layer until its KV is in place, so the load overlaps the forward pass. A step that replays a full CUDA graph never calls `wait_for_layer_load`, so the provider finishes the load before that step starts. |

`DOCUMENT_KV_PARTIAL_LOAD_FRACTION` (default 1) loads only that fraction of each
matched document prefix, in whole blocks, and leaves the rest for vLLM to
recompute. Recomputed tokens attend across the full prompt, so a partial load is
a different method for answer quality. Complete-prefix methods such as KV Packet
refuse a fraction below 1.

A full load reads and verifies all of the payload's bytes under every strategy
(from the layer-major copy for `layerwise`), including the tail past the last
whole block, which vLLM recomputes. Its cold-read attestation therefore covers
the whole payload, as the release gate requires. A partial load under `parallel`
or `layerwise` reads only the chunks that cover the blocks it injects.

`parallel` and `layerwise` verify each chunk against a digest in a sidecar
written next to each payload. They need handoffs generated with
`cachet-benchmark-handoff-bundles --payload-chunk-checksums`, which records each
vLLM handoff's `payload_chunk_checksum`: the chunk sizes, the chunk digests' hash
(BLAKE3, or SHA-256 with `--payload-chunk-digest sha256`), and a SHA-256 over the
payload's chunk digests. BLAKE3 needs the `blake3` package, which vLLM installs. Then build the sidecars:

```bash
python -m vllm_kv_injection.cold_load \
  --manifest /data/handoffs/hotpotqa-manifest.json \
  --workers 8 \
  --summary-json /data/handoffs/cold-load-sidecars.json
```

A benchmark plan that generates handoffs can do both:
`cachet-benchmark-plan --benchmark-handoff-payload-chunk-checksums` records the
checksums, and `--benchmark-handoff-cold-load-sidecars chunk_digests` (for
`parallel`) or `layer_major` (for `layerwise`) adds a step after each dataset's
generation that runs this builder with 8 workers.

The builder verifies each payload against its handoff's `payload_checksum` and
`payload_chunk_checksum`, then writes the per-chunk digests (schema
`cachet.cold_load_sidecar.v3`, or `v2` for SHA-256) and a layer-major copy as large as the payload
(`--no-layer-major` skips it). With 8 workers the previous (v1)
builder, which does the same reads and hashing, built sidecars for 72 payloads
(67 GB) in 68 s on L4. The loader never re-hashes the whole payload; it accepts
a sidecar only when the sidecar's digests hash to the handoff's
`payload_chunk_checksum`, so a rewritten sidecar cannot substitute payload
bytes. Checking that hash took under 1 ms for a 32K-token, 36-layer payload on a
CPU VM. A `parallel` or `layerwise` load fails, as a checksum mismatch does, if
its handoff has no `payload_chunk_checksum` or its sidecar is missing, predates
v2, or does not match. `serial`, `split`, and `pipelined` hash the whole
payload and need neither.

With `telemetry_jsonl` set on a CUDA device, the provider also writes one
`document_kv.vllm_native_provider_step.v1` record per step that carries loads,
with GPU-event times from `start_load_kv` to the end of the load and from there
to the end of the forward pass. Under `DOCUMENT_KV_EVICT_PAGE_CACHE=1`, every
load that reads its payload file cold carries `timings_ns.page_cache_evict`, the
time spent dropping the payload's pages before the read. That eviction runs
inside the measured load.
On L4 it took about 0.2 s/GB when the payload's pages were resident and about
0.01 s/GB when they were not; in a 0.3.0 release-flow run it added 0.97 s to
the median 32K-token NIAH load. A cold start in production has no resident
pages to drop.

The release flow therefore uses `DOCUMENT_KV_EVICT_PAGE_CACHE=external`: the
benchmark runner evicts before it sends each request, and the provider only
checks with `mincore` that no page of the file it reads (the layer-major copy
under `layerwise`) is resident. Load records carry that check's time as
`timings_ns.page_cache_check`, and attestation records name the mode in
`page_cache_eviction` (`provider` or `external`). The check is part of the
measured load: in the 0.3.1 release runs it took a median of 52 ms on L4 and
72 ms on A10G for a 32K-token payload with no resident pages. Eviction cannot
drop pages that a process still maps, so a payload the server maps across
requests would fail the check rather than be measured warm.

### L4 Results

Two L4 runs (`g6.8xlarge`, Databricks runs `128617491309725` and
`757316417920776`) compared the strategies on the first 18 rows of each release
dataset (two per NIAH cell), one request at a time, with BF16 Vanilla handoffs
on `/local_disk0`. The second run also dropped every handoff page from the page
cache before each strategy. These are canary results, **provisional /
non-publication-qualified**: the measurements are not committed as sanitized
records. Median TTFT speedup over baseline prefill in the second run, as
defined in [vLLM Release Benchmark](#vllm-release-benchmark):

| Strategy | Biography | HotpotQA | MuSiQue | NIAH | NIAH 32K median TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline prefill | 1× | 1× | 1× | 1× | 10.79 s |
| `serial` | 0.69× | 0.86× | 0.91× | 1.30× | 6.01 s |
| `pipelined` | 0.74× | 1.28× | 1.41× | 2.27× | 3.57 s |
| `parallel`, 4 readers | 0.83× | 1.76× | 1.86× | 2.93× | 2.64 s |
| `parallel`, 8 readers | 0.83× | 2.25× | 2.49× | 4.10× | 1.88 s |
| `layerwise`, 4 readers | 0.94× | 2.02× | 2.17× | 3.41× | 2.22 s |
| `layerwise`, 8 readers | 0.94× | 2.95× | 3.38× | 5.69× | 1.53 s |
| `layerwise`, 8 readers, partial 0.9 | 0.95× | 3.03× | 3.39× | 4.82× | 2.17 s |
| `layerwise`, 8 readers, partial 0.75 | 0.93× | 2.25× | 2.42× | 2.54× | 4.30 s |

- Every full-load strategy returned the same output as `serial` for all 72
  requests (greedy, 16 tokens); partial loads changed 28 or 29 of them.
- `serial` spends 86–89% of a HotpotQA, MuSiQue, or NIAH load (73% for
  Biography) reading and hashing, back to back on one thread. A 32K-token NIAH
  payload (4.82 GB) takes 4.88 s of 5.66 s, and `split` reads the same payload
  in 2.35 s and hashes it in 2.75 s. `pipelined` overlaps the two and is then
  bound by one-thread SHA-256 at about 1.7 GB/s.
- Parallel reads scale until the disk: the node's NVMe RAID0 delivered about
  3.6 GB/s to parallel readers, and `layerwise` with 8 readers loaded a
  32K-token payload at about 3.5 GB/s. Faster loads need fewer bytes or faster
  storage.
- At the same reader count `layerwise` beats `parallel`, because it overlaps
  the per-layer re-RoPE and injection (0.37 s for a 32K-token payload) as well
  as the forward pass (37–72 ms) with the read.
- Partial loads did not pay off. vLLM recomputes the unloaded tail in
  chunked-prefill steps after the load step: on NIAH 32K, recomputing the last
  quarter took about 3 s, against about 0.35 s to load it. At 0.9, Biography,
  HotpotQA, MuSiQue, and NIAH 8K moved by under 3%, and NIAH 16K and 32K got
  slower.
- In these runs Biography stayed below 1×: its documents have a median of 250
  cached tokens, and baseline prefill reached a first token in 89 ms.
- The first run also timed evicting pages the previous strategy had left
  resident. Its times were higher, and it also ranked `layerwise` above
  `parallel` at both reader counts.
- Both runs predate full loads reading the payload tail. A load that ended on a
  chunk boundary skipped the tail past the last whole block (at most 2.2 MB), so
  21 loads per `parallel` run and 3 per `layerwise` run were not attested cold.

## Storage-Reader Benchmark

The synthetic reader benchmark writes one packed shard and reports p50/p95
read latency and throughput for Memory, Disk, and Unity Catalog Volume readers:

```bash
python -m document_kv_cache.storage_benchmark \
  --workspace-dir /local_disk0/cachet-storage-benchmark \
  --uc-volume-root /Volumes/catalog/schema/volume/cachet-storage-benchmark \
  --chunk-count 64 \
  --chunk-bytes 1048576 \
  --repeats 4 \
  --parallelism 8 \
  --output-json storage-benchmark.json
```

Omit `--uc-volume-root` for a local UC-reader smoke test, or repeat `--reader`
to select backends such as `--reader memory --reader disk`. The output has
`storage_evidence` for the selected readers and `release_storage_evidence` for
the strict Memory + Disk + real Unity Catalog Volume release gate; both report
missing readers, reader errors, absent metrics, and whether the UC root is a
`/Volumes/<catalog>/<schema>/<volume>` path when required.
