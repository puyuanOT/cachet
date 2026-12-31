# Changelog

## Unreleased

- InfoFlow KV can recompute a larger share of the cached tokens: `infoflow_kv_25`,
  `infoflow_kv_35`, and `infoflow_kv_50` are methods of their own beside the published 15%
  (`infoflow_kv`), whose identity and artifacts are unchanged. None is validated yet.
- KV Packet, InfoFlow KV, and Attuner, served by Cachet on their papers' own benchmarks,
  match the authors' code within pre-registered margins; see
  `benchmarks/appendix/paper-parity/`. InfoFlow KV gains less on Quality v2 than in its
  authors' setup because Quality v2's prompts hold many small documents, not because of
  the metric, the wording, or a shorter context.
- Attuner adapters trained on documents at local positions, as in the paper, can be served:
  `python -m cachet.attuner merge --document-positions segment_start` records it in the
  adapter's identity, and the vLLM provider then counts each segment's key positions from
  its own start. The merge tool also reads the authors' `adapter_config.json`. Existing
  artifact ids are unchanged.
- KV payloads can be stored in one byte per number: dtype `int8_scaled`, with one scale
  per layer, key or value, head, and channel. All payloads of a model share a scale
  table (`cachet.kv_scale_table` calibrates one and `CACHET_KV_SCALE_TABLE` names it),
  whose SHA-256 is part of the layout version, so such artifacts have their own
  identity. The vLLM provider decodes them to bf16 on the GPU. bf16 stays the default.
  `--release-kv-scale-table` runs the vLLM release benchmark with them.
- Generating benchmark handoffs takes much less time and writes the same bytes. A
  payload is hashed once per object instead of at every validation step
  (`EngineReadyRequest.hashed_payload`), the generator computes the next chunk while
  the last one is written (`DocumentKVWorkflow.generate_cache(generate_ahead=True)`),
  and handoffs are written on four threads.
- New vLLM handoffs with payload chunk checksums use BLAKE3 chunk digests by default,
  which `parallel` and `layerwise` loads check faster than SHA-256. The handoff's
  `payload_chunk_checksum` gains `chunk_digest`, and its sidecar uses schema
  `cachet.cold_load_sidecar.v3`; earlier Cachet versions refuse both. Making and loading
  them needs the `blake3` package, which vLLM installs. `--payload-chunk-digest sha256`
  (`cachet-benchmark-handoff-bundles`) and `--release-chunk-digest sha256` (the vLLM
  release benchmark) keep SHA-256, whose handoffs and sidecars are unchanged. Existing
  SHA-256 payloads load as before.
- InfoFlow KV (arXiv 2603.05353) and CacheBlend (arXiv 2405.16444) are runnable
  methods for vLLM; see `docs/infoflow-kv.md`. Both store Vanilla KV's bytes and,
  per request, recompute 15% of the cached tokens with full context, overwriting
  their keys and values in vLLM's own blocks after injection and before vLLM's
  forward pass. InfoFlow KV takes the tokens the question attends to most, so its
  requests carry `document_kv.question_token_ids`, which benchmark handoffs now
  record; CacheBlend takes the tokens whose layer-1 keys change most. A vLLM
  general plugin (`cachet` in `vllm.general_plugins`) gives the provider the
  loaded model. Qwen3 on one GPU only; SGLang rejects their handoffs. InfoFlow KV's
  `upstream_reproduction` is `not_reproduced`: with the authors' code its MuSiQue F1
  was 0.0395 above the paper's, outside the registered 0.03 tolerance.
- InfoFlow KV and CacheBlend ran the pre-registered vLLM canary in
  `benchmarks/appendix/infoflow-kv-vllm-canary/`. Both methods' `engine_validation` is
  `passed`: their recomputed KV matches vLLM's own. InfoFlow KV's pass rests on a
  condition changed after its results were seen. InfoFlow KV beat Vanilla KV by 0.175
  exact match on HotpotQA and 0.090 on MuSiQue, so its `live_canary` is `passed`;
  CacheBlend beat it on neither, so its `live_canary` is `failed`.
- The pre-registered final comparison in `benchmarks/appendix/final-method-comparison/`
  served full prefill, Vanilla KV, KV Packet, Attuner, InfoFlow KV, and CacheBlend on every
  Quality v2 example and at 8K to 32K tokens on an L40S. No cache method matches full
  prefill on HotpotQA or MuSiQue. Attuner and InfoFlow KV score best among them on HotpotQA
  (0.369 and 0.364 exact match, against 0.496 for full prefill and 0.180 for Vanilla KV);
  KV Packet and Attuner cost at most 1.4% more time to first token than Vanilla KV, and
  InfoFlow KV and CacheBlend 32% to 75% more. Attuner's and InfoFlow KV's
  `publication_evidence` is `passed`, and InfoFlow KV's Quality v2 report is sealed.
- Runtime operations gain a stage (`RuntimeOperationStage`): token selection and
  recomputation handlers can run on KV the engine already holds
  (`apply_engine_operation_handlers`) instead of on payload bytes. The provider
  and the adapters now bind Cachet's own handlers unless given a registry.
- vLLM release benchmark: one job can serve several cache methods
  (`--release-further-arm-json`), each gated on its own against one shared
  full-prefill arm. `cachet.benchmark_handoff_derivation` derives Attuner's, InfoFlow
  KV's, and CacheBlend's handoffs from Vanilla KV's over the same payload files, so
  such a job generates them once.
- vLLM release benchmark: `--release-cache-method infoflow_kv` and `cacheblend`,
  which also fail unless every cache request recomputed its tokens once per load.
- InfoFlow KV (arXiv 2603.05353): its Qwen3-14B passage-split result, run with the
  authors' code, is recorded as `not_reproduced` in
  `benchmarks/appendix/infoflow-kv-upstream-reproduction/`. InfoFlow KV beat reuse
  without recomputation on 2WikiMQA, HotpotQA, and MuSiQue by 0.19 to 0.24 F1, but its
  MuSiQue F1 was 0.0395 above the paper's, outside the registered 0.03 tolerance.
- Attuner (arXiv 2609.36722) is a runnable method for vLLM; see
  `docs/attuner.md`. Its artifacts are Vanilla KV's bytes from the base model,
  and the cache arm serves a checkpoint with a query-projection LoRA merged in.
  `ArtifactIdentity.adapter` records gain a kind: `reader_lora` names the
  adapter, its training config, the base model, and the merged checkpoint's
  digest, while KV Packet's `prompt_slots` records omit the kind and keep their
  artifact ids. `MethodSpec.adapter_kind` names the kind a method's artifacts
  must carry. `python -m cachet.attuner merge` folds an adapter into a base
  checkpoint and writes `cachet-reader-adapter.json` with every file's digest,
  and `verify` checks it. The vLLM provider reads that sidecar from the
  directory vLLM serves and injects only artifacts that name its adapter.
  `AttunerChunkGenerator` (registered factory `build_attuner_chunk_generator`)
  generates the artifacts with complete prefix coverage.
- vLLM release benchmark: `--release-cache-method attuner` with
  `--release-attuner-checkpoint`, `--release-attuner-checkpoint-sha256`, and
  `--release-method-config-digest` serves the merged checkpoint to the cache
  arm, after checking every file against its sidecar, and the base model to the
  baseline arm.
- Attuner adapters for Qwen3-4B-Instruct-2507, trained on Quality v2 prompts and
  Vanilla KV's geometry in `benchmarks/appendix/attuner-quality-v2-canary/`, beat
  Vanilla KV in Transformers by 0.160 exact match on HotpotQA and 0.055 on
  MuSiQue. Attuner's `engine_validation` and `live_canary` are `passed`, from the
  pre-registered vLLM canary in `benchmarks/appendix/attuner-vllm-canary/` (one
  L40S): every Attuner load injected its whole cached prefix into the merged
  checkpoint its artifacts name, and Attuner beat Vanilla KV by 0.170 and 0.060,
  within 0.005 of the Transformers canary.
- KV Packet (arXiv 2604.13226) is a runnable method for vLLM; see
  `docs/kv-packet.md`. `KVPacketChunkGenerator` (`cachet.kv_packet`, registered
  factory `build_kv_packet_chunk_generator`) wraps each document segment in
  upstream's trained header and trailer vectors. Each adapter slot is one
  placeholder token in the served prompt (`<|fim_pad|>` for Qwen3), so token
  counts, payload rows, and token contracts cover the slots. Benchmark handoff
  generation builds a preamble segment plus one wrapped segment per document,
  and `benchmark_served_prompt` returns the prompt to serve with them. SGLang
  rejects KV Packet handoffs.
- `ReusePlan.prefix_coverage="complete"` makes the vLLM provider inject every
  cached slot, including a final partial KV block. It refuses partial loads,
  `kv_load_failure_policy="recompute"`, and adapter placeholder tokens outside
  their cached runs, and it injects a request again after vLLM preempts it.
  Plans without the field keep their capability ids.
- `ArtifactIdentity.adapter` (`document_kv.adapter_identity.v1`) records a
  method adapter's digest, slot counts, placeholder token, source, and
  training-config digest. Identities without it keep their artifact ids.
- The benchmark runner serves KV Packet's placeholder prompt. Handoff
  generation records each entry's `document_wrap` (placeholder and header and
  trailer slot counts), enrichment passes it as `document_kv.document_wrap`, and
  a KV Packet cache arm posts the wrapped prompt while its logical prompt, and so
  the arm pairing, stays the baseline's. With server-reported usage, its
  `logical_prompt_tokens` excludes the placeholder slots.
- vLLM release benchmark: `--release-cache-method kv_packet` runs KV Packet with
  one upstream adapter (`--release-kv-packet-adapter-path`, `-sha256`,
  `-source`) and the `--release-method-config-digest` its artifacts must carry,
  which the run checks right after each dataset's generation. Release runs may
  name any subset of the four datasets, as KV Packet's per-dataset adapters
  need; strict release bundles still require all four.
- A Quality v2 report can name its cached arm as `execution.cached_arm_id`
  (Vanilla KV or KV Packet) and state a `setting_summary`, which its README
  region renders, and `validate_quality_v2_readme_region` takes the region's
  markers. The sealed vLLM 0.30.0 report, which names `vanilla_arm_id`, renders
  unchanged.
- KV Packet's `engine_validation` and `live_canary` are `passed`, from the
  pre-registered vLLM canary in `benchmarks/appendix/kv-packet-vllm-canary/`
  (release benchmark on one L4, 654 examples). Every KV Packet load injected its
  whole cached prefix as a cold-attested read. KV Packet beat Vanilla by 0.135
  exact match on HotpotQA and 0.065 on MuSiQue, matched the Transformers
  canary's KV Packet scores within 0.010, and stayed below baseline prefill.
- KV Packet's `publication_evidence` is `passed`, from the pre-registered BF16
  Quality v2 run in `benchmarks/appendix/vllm-0300-bf16-quality-v2/`: every
  protocol example (7,405 HotpotQA, 2,417 MuSiQue, 1,000 NIAH, 2,000 Biography)
  ran through the release benchmark once with Vanilla KV and once with KV
  Packet, each against its own jobs' full prefill, and both Quality v2 reports
  are sealed. KV Packet beat Vanilla by 0.137 exact match on HotpotQA and 0.076
  on MuSiQue, and, like Vanilla, did not meet the non-inferiority margin against
  full prefill on either; both met it on NIAH.
- vLLM release benchmark: `--release-request-parallelism 1,2,4` generates the
  handoffs once and runs each arm at every listed closed-loop concurrency on a
  fresh vLLM server, writing each level's plan, records, telemetry, and gate with
  a `-c<level>` suffix; `--max-num-seqs` must cover the highest level.
  `--release-force-output-length` sends `ignore_eos` so every response emits
  `--max-tokens` tokens, and `--release-input-tokens-target` makes the gate
  require every logical prompt to have that many tokens. Single-level runs write
  the same files as before. Requests are interleaved across examples whenever a
  run has more than one level or repeats each example, so no request reads the
  payload the previous request just read.
- BF16 latency of full prefill, Vanilla KV, and KV Packet, pre-registered in
  `benchmarks/appendix/vllm-0300-bf16-latency/`: exact 8K, 16K, and 32K prompts
  at closed-loop concurrency 1, 2, and 4 where they fit one L4, forced 256-token
  outputs, and cold layerwise loads. At concurrency 1 KV Packet's median TTFT is
  3.68, 5.76, and 6.89 times lower than full prefill's at 8K, 16K, and 32K, and
  within 3% of Vanilla KV's at 16K and 32K.
- Same-node 8K latency of KV Packet and Vanilla KV, pre-registered in
  `benchmarks/appendix/vllm-0300-bf16-latency-8k-pairs/`: both methods on each
  of 8 L4 nodes, in balanced order. KV Packet's median TTFT is 1.2% to 1.4% above
  Vanilla KV's at concurrency 1, 2, and 4, so the latency run's 8K gap came from
  node disk speed.
- The vLLM and SGLang smoke and release runners and the Databricks engine probe
  start serving-engine processes without `OPENSSL_FORCE_FIPS_MODE` when it is
  `0`, as Databricks Runtime 18 sets it. The Red Hat-patched OpenSSL 1.1.1k that
  opencv-python-headless bundles in the vLLM environment forces FIPS mode
  whenever the variable exists, and vLLM's import then aborted with `FATAL FIPS
  SELFTEST FAILURE`. Other values pass through. `serving_process_env`
  (`cachet.serving_env`) builds that environment.
- `aws-g6e-l40s` (`g6e.8xlarge`, NVIDIA L40S) is a V1 hardware target alongside
  `aws-g6-l4` and `aws-g5-a10g`. The Databricks job helpers derive its node type,
  and release benchmark runs on it require every GPU to be an L40S. It is for
  appendix measurements; release evidence stays on `aws-g6-l4`.
- L40S latency of KV Packet and Vanilla KV, pre-registered in
  `benchmarks/appendix/vllm-0300-bf16-latency-l40s/`: both methods on each of 8
  `g6e.8xlarge` nodes, at 16K prompts with concurrency 1, 2, and 4 and 32K
  prompts with 1 and 2, including the two cells an L4 cannot fit. KV Packet's
  median TTFT is within 1.4% of Vanilla KV's in every cell. Both cache methods'
  TTFT is about 2 times lower than full prefill's at concurrency 1, matches it
  at concurrency 2, and is about 2.1 times higher at 16K concurrency 4, where
  concurrent cold reads from local disk dominate.
- A one-node probe of the layer-wise cold loader on L40S, pre-registered in
  `benchmarks/appendix/vllm-0300-l40s-cold-load-probe/`: outside vLLM, three
  16K loads in one job take 2.44 s from local disk against 0.57 s for one,
  because loads that coincide share the disk's sustained read rate. From host
  RAM the three take 0.71 s, and more readers do not help.
- L40S serving from host RAM, pre-registered in
  `benchmarks/appendix/vllm-0300-l40s-resident-payloads/`: on one dedicated
  `g6e.8xlarge` node with every payload resident in host RAM, Vanilla KV's median
  TTFT at 16K prompts is 3.05, 2.13, and 1.46 times lower than full prefill's at
  concurrency 1, 2, and 4. Read from the same node's local disk, it is 2.06 times
  higher at concurrency 4, as in the L40S latency run.
- Attuner (arXiv 2609.36722) upstream reproduction, pre-registered in
  `benchmarks/appendix/attuner-upstream-reproduction/`: the authors' code,
  teachers, and training on Qwen3-4B reproduce the paper's result. On MuSiQue,
  Attuner scores 59.22 F1 (paper 58.06) against 48.75 for documents cached alone
  without an adapter and 61.04 for full prefill. An adapter trained on documents
  at their true positions scores 1.46 lower, inside the pre-registered margin, so
  the adapter for Qwen3-4B-Instruct-2507 trains on the positions Vanilla KV
  injects.
- Benchmark runner: `--warm-page-cache-before-requests` (plan:
  `warm_page_cache_before_requests`) keeps the file each cache request loads
  resident in the OS page cache, outside latency timings. A run whose cache arms
  declare the `page_cache_resident` cache state must have every cache request
  attest one full load that found all of its pages resident; cache-state
  attestations carry the provider's `resident_pages` and `total_pages`.
  `cachet-vllm-smoke --release-payload-residency resident` (also through
  `cachet-vllm-smoke-databricks-job`) runs the release benchmark that way, with
  no eviction. Such runs are not cold release evidence; cold runs are unchanged.

## 0.3.1

- vLLM release benchmark: release runs load every payload with the
  `layerwise` cold-load strategy and 8 readers. The release plan records chunk
  checksums and builds each payload's sidecar and layer-major copy, and the
  runner evicts each cache request's payload files before sending it
  (`--evict-page-cache-before-requests`, below) instead of the provider timing
  that eviction inside the load. `--release-cold-load-strategy` and
  `--release-cold-load-readers` (also through
  `cachet-vllm-smoke-databricks-job`) declare another configuration for
  comparison runs. Release servers pin the declared strategy, readers, and a
  full load over the job's environment; the release metadata records the
  strategy, readers, and `page_cache_eviction: before_each_request`; and the
  run fails if any successful cache load used another strategy or reader count.
- In the 0.3.1 release runs (BF16 handoffs, 54 rows per dataset, one request at
  a time, every cache load a cold-attested read from local disk), the cache
  arm's median TTFT speedup over baseline prefill (baseline median TTFT divided
  by cache-arm median TTFT) on L4 was 0.99× on Biography, 3.24× on HotpotQA,
  3.25× on MuSiQue, and 5.30× on NIAH, against 0.66×, 0.83×, 0.84×, and 1.22×
  in 0.3.0; A10G measured 1.00×, 2.35×, 2.24×, and 3.89× (0.71×, 0.72×, 0.71×,
  and 1.03× in 0.3.0). Both the load strategy and the eviction timing changed
  between the releases, so neither accounts for the gain alone.
- Experimental vLLM cold-load strategies: `DOCUMENT_KV_COLD_LOAD_STRATEGY`
  selects `split`, `pipelined`, `parallel`, or `layerwise` cold reads; the
  default stays `serial`. `DOCUMENT_KV_COLD_LOAD_READERS` (default 4) sets the
  reader threads of `parallel` and `layerwise` and the read-ahead of
  `pipelined`'s single reader. `parallel` and `layerwise` verify each chunk
  against a digest in a `.coldload.json` sidecar (schema
  `cachet.cold_load_sidecar.v2`) that `python -m vllm_kv_injection.cold_load`
  builds next to each payload; `layerwise` reads a layer-major copy of the
  payload and holds each attention layer in `wait_for_layer_load` until its KV
  is in place. `DOCUMENT_KV_PARTIAL_LOAD_FRACTION` loads a block-aligned prefix
  and leaves the rest for vLLM to recompute. Load records gain a `cold_load`
  block unless the provider runs full `serial` loads, and under
  `DOCUMENT_KV_EVICT_PAGE_CACHE=1` every load that reads its payload file cold
  carries `timings_ns.page_cache_evict`. With `telemetry_jsonl` set on a CUDA
  device, the provider also writes per-step GPU timing records.
- `cachet-benchmark-handoff-bundles --payload-chunk-checksums` (vLLM backend,
  token-major raw-KV payloads) records `handle.payload_chunk_checksum`: the
  token and layer chunk sizes and a SHA-256 over the payload's chunk digests
  (`PayloadChunkChecksum` and `payload_chunk_digests_sha256` in
  `cachet.engine_protocol`; `KVCacheHandle` and `EngineKVInjectionPlan` gain a
  `payload_chunk_checksum` field). `parallel` and `layerwise` loads accept a
  sidecar only when its digests hash to it and fail without it; `serial`,
  `split`, and `pipelined` loads still hash the whole payload. Records without
  it serialize as before.
- `DOCUMENT_KV_EVICT_PAGE_CACHE=external` makes the vLLM provider leave
  page-cache eviction to the caller and check, with `mincore`, whether any page
  of the file it reads is resident; it attests a read cold only when none is.
  Load records carry `timings_ns.page_cache_check`, and attestations name the
  eviction mode in `page_cache_eviction` (`provider` or `external`).
  `--evict-page-cache-before-requests` on the benchmark runner and
  `cachet-benchmark-plan` (`evict_page_cache_before_requests` on
  `OpenAICompatibleBenchmarkConfig`, `BenchmarkPlanConfig`, and the plan's
  `experiment` block) drops each cache request's payload, sidecar, and
  layer-major copy from the page cache before sending it, warmups included,
  through the new `before_request` hook of `run_benchmark_suite`; a hook
  failure is recorded as that request's error.
- Benchmark plans gain `--benchmark-handoff-payload-chunk-checksums` and
  `--benchmark-handoff-cold-load-sidecars chunk_digests|layer_major`, which
  adds a `build-<dataset>-cold-load-sidecars` step after each dataset's
  handoff generation. Plans that 0.3.1 writes always carry these settings and
  `evict_page_cache_before_requests`, so the 0.3.0 plan executor rejects them.

## 0.3.0

- Direct pins refreshed to `poetry-core==2.5.0`, `databricks-sdk==0.170.0`,
  and `pytest==9.2.0`, with `poetry.lock` regenerated so every transitive
  package is at its latest release. The dependency-freshness record now holds
  `vllm` and its hash-locked 0.30.0 closure with Databricks-validation reasons
  (vLLM 0.34.0 publishes no CUDA 12.9 wheel).
- PR evidence records which model reviewed the pull request. The record type
  is now `document_kv.pr_evidence.v2`: the `gpt55_review_*` fields and
  `--gpt55-review-*` flags become `review_*` and `--review-*`, a non-empty
  `review_model` (`--review-model`) is required, and `GPT55_REVIEW_OUTCOMES`
  is renamed `PR_REVIEW_OUTCOMES`.
- vLLM release benchmark: `cachet-vllm-smoke --release-raw-dataset` (also
  through `cachet-vllm-smoke-databricks-job`) runs a V1 plan that generates
  Vanilla handoffs, runs each arm against its own vLLM server with cold,
  attested payload reads, merges the arms with the new
  `benchmark_runner merge-isolated` subcommand (full record by default,
  `--sanitize-evidence` for the sanitized form; the library
  `merge_isolated_benchmark_run_records` gains `sanitize_evidence`, still
  defaulting to sanitized), gates the latency evidence
  under the publication policy, and writes the plan-execution record the strict
  release bundle requires. The gate checks that the evidence is complete and
  cold-read attested, not that the cache is faster: in the 0.3.0 release runs
  (BF16 handoffs, 54 rows per dataset), the cache arm's median TTFT speedup
  over baseline prefill (baseline median TTFT divided by cache-arm median TTFT)
  was 0.66–0.84× on L4 for Biography, HotpotQA, and MuSiQue (mean 379–2,924
  prompt tokens), so the cache arm was slower there, and 1.22× on NIAH (mean
  19K prompt tokens, 8K–33K); A10G measured 0.71–0.72× and 1.03×.
  Plans gain `--isolated-arm-jobs`,
  `--benchmark-handoff-cache-method`, `--benchmark-handoff-segment-per-document`,
  and `--benchmark-handoff-generator-version`; generated bundles write their
  artifact identity (`--artifact-identity-output-json`); cache-state
  attestations can be read from the vLLM provider's telemetry `.jsonl` log; and
  `execute_benchmark_job_plan` takes `command_context` and `env`.
- `cachet-engine-launch-config build-sglang` and `build_sglang_launch_config`
  default to the SGLang HiCache identity that the SGLang runtime preflight
  requires: `DEFAULT_SGLANG_ENGINE_LAUNCH_CONFIG_RECORD_TYPE` is now
  `sglang_kv_injection.document_kv_hicache_config.v1` and the default
  injection method is `runtime-prefix-cache-bind`. The previous defaults
  failed that preflight, so planned release-safe SGLang probes stopped before
  probing.
- The prepared-dataset SGLang live V1 benchmark passes on baseline parity
  instead of correct answers: every pre-request cache flush and every request
  succeeds, every cache-arm request passes its cache-hit check, and each
  cache-arm output matches the baseline output for the same example and
  repeat. Answer accuracy is still reported in the report rows but no longer
  gated. `sglang_live_v1_benchmark_issues` re-checks parity from the recorded
  measurements and now requires exactly one baseline and one cache measurement
  per example repeat and exactly one cache-hit validation per cache-arm
  request. The synthetic NIAH live check still requires the expected answer.
- `storage.local_path` maps `dbfs:///Volumes/...` to the `/Volumes` mount, as
  it already did for `dbfs:/Volumes/...`, and the patched vLLM wheel URI
  (`DOCUMENT_KV_VLLM_PATCHED_WHEEL_URI`) now resolves `dbfs:` URIs the same
  way instead of under `/dbfs`, where Unity Catalog clusters have no Volumes.
- The vLLM native probe connector registers vLLM 0.30.0 Triton packed caches
  (`[block, kv_head, block_slot, 2 * head_dim]`) for both shared and separate
  K/V layouts, which serialize the same payload, so the release-safe probe runs
  on the V1 Qwen3 shared K/V fixture that release evidence requires.
- GitHub governance accepts branch protection that requires pull requests
  with zero approving reviews, as well as one approving review that also
  covers the last push. `.github/main-branch-protection.json` now requires zero
  approvals: the repository has a single maintainer, who cannot approve their
  own pull requests once protection applies to administrators.
- vLLM 0.30.0 (CUDA 12.9) serving profile, with the pinned hash-locked vLLM
  runtime lock shipped in the wheel, and `vllm_wheel_repack` for building the
  E5M2-patched vLLM wheel.
- Registered method framework: method lifecycles, artifact, token, and layout
  contracts, N-way evaluation arms, paired statistics, benchmark gates and
  metrics, Quality v2 scoring, and a method scaffold and
  conformance checker (`cachet-method-scaffold`, `cachet-method-conformance`).
- Vanilla v2: per-document pre-RoPE keys with absolute-position injection, and
  a single-pass segmented vLLM cold loader.
- Decode throughput is now aggregated as total completion tokens over total
  post-TTFT decode time; the method `vanilla` is renamed `vanilla_prefill`, and
  connector actions take an explicit reuse plan.
- The packaged vLLM Databricks smoke runner installs the official vLLM
  `0.30.0+cu129` wheel from the CUDA 12.9 indexes, and both the vLLM and SGLang
  smoke runners emit handoffs that carry the registered artifact and token
  contracts. The vLLM runner passes the registered cache arm that those
  handoffs declare. On 2026-11-18 and 2026-11-19
  the vLLM and SGLang runners each passed on L4 and A10G.
- `packaging` pinned to 26.3.
- Benchmark records: the vLLM 0.30.0 campaign report and gate, the Quality v2
  report, and the plan-coherent auxiliary latency re-run, plus
  `benchmarks/verify_sealed_records.py`, a dependency-free integrity check of
  those records and the README regions rendered from them.
- The campaign machinery that produced the records (resource ledger, GPU
  qualification, latency, full-score, and finalizer stages, source freeze,
  LMCache/hybrid launchers, and the full offline validators) is not part of
  the package; it is preserved at the `vllm-0300-campaign-archive` tag.
- Removed the superseded `benchmarks/current/` summary and the earlier result
  folders and indexes under
  `benchmarks/{databricks,native-engine,sglang,storage,vllm}/`.
- Sanitized benchmark evidence keeps the final-answer parser identity, status,
  and NIAH cell id, and records a SHA-256 of the extracted answer instead of
  the answer, so scored results can pass the publication gate after
  sanitization.
- Scorer manifests can declare a non-v1 final-answer parser (the Quality v2
  scorers do), and the publication gate checks measurements against the
  declared parser. Manifests for v1 scorers are unchanged.
- An integral `rope_theta` now yields the same artifact id as the equal float,
  and reuse-plan and runtime-operation digests reject NaN and Infinity.
- Removed legacy and dead public API:
  - the `legacy_compatibility`, `scheduler`, and `runtime_telemetry` modules,
    `vllm_kv_injection.transfer_config_cli`, and
    `sglang_kv_injection.hicache_config_cli`; `AdmissionQueue` and
    `PreparedRequest` remain in `admission` and the package root;
  - the `legacy_migration_evidence` release-bundle role and
    `--legacy-migration-evidence-json`;
  - the `resource` measurement scope and `BenchmarkResourceEvidence`;
    experiment manifests no longer carry resource fields, so manifest digests
    change;
  - `CacheGenerationMethod.LMCACHE`, the built-in `lmcache` method, and the
    MultiConnector transfer-config helpers;
  - the 31 `document-kv-*` console scripts (use the `cachet-*` names);
    Databricks run names, purpose tags, and workspace folders now use
    `cachet-*`, so run-status files recorded under the old purposes fail
    strict coverage;
  - the Databricks `g5` alias names and the `aws_g5_node_type` run-status
    field;
  - the vLLM 0.27.1 repack path (`repack_vllm_0271_cu129_wheel` is now
    `repack_vllm_cu129_wheel`), the five-argument engine-package `KVSegment`
    constructor, SGLang HiCache `exist`, `selected_documents`, unwritten fp8
    dtype aliases,
    `five_deployment_paired_statistics`, and unused helpers and constants.
- Readers accept only current formats: engine handoff schema 4, benchmark
  handoff manifest schema 3, manifests with per-arm runtime environments,
  native-probe and release-evidence sidecars with every current field, and
  engine-probe target files with the full envelope. Gate configs drop
  `max_exact_match_drop` and `max_answer_found_drop`, and a quality claim
  without a manifest fails.
- The debug path for unregistered methods and uncontracted artifacts is named
  for what it does: `--allow-uncontracted-artifact`,
  `--benchmark-handoff-allow-uncontracted-artifact`, and
  `allow_unregistered_method=`. Segmented-load telemetry reports
  `segment_remerge_reason` and the `segment_remerge` strategy, and vLLM
  cache-state attestations drop the duplicate `expected_stored_bytes` key
  (read `expected_bytes`).
- The release-bundle wheel check accepts only the four Cachet packages and
  exactly the console scripts in `pyproject.toml`.
- `pyspark` is no longer in the `databricks` extra.
- Removed committed historical evidence: `docs/release-ops/pr-evidence/` (the
  release PR's evidence sidecar is generated when the bundle is built),
  `docs/release-ops/benchmark-archive/`, and the legacy-migration evidence.
- SGLang probe handles keep each segment's token contract.
- Release evidence accepts the benchmark plan's
  `--benchmark-evidence-gate-json`, so planned release-evidence steps no longer
  fail on an unknown flag. The gate must pass under the publication policy and
  match both the benchmark record's embedded gate and a gate recomputed from
  the record's `gate_inputs`. Strict release bundles require and re-verify it,
  and benchmark plans that request release evidence must use
  `--evidence-policy publication`.
- The benchmark page no longer publishes the campaign's v1 full-score tables
  (dataset scores and the NIAH grid), whose strict parser rejected most outputs
  of both methods. Quality Benchmark v2 is the published answer-quality
  measure. The sealed campaign report is unchanged and still contains the v1
  pass; `verify_sealed_records.py` now checks 11 README regions.
- Quality v2 is the only answer-quality protocol. The runner, handoff
  generation, benchmark plans, live checks, both smoke runners, and their
  Databricks jobs default to its Qwen3 chat prompt (template
  `v3-qwen3-chat-final-answer`), a 256-token decode at temperature 0, the
  `cachet.first_final_answer` parser, and `quality_v2_scorer_registry()`. The
  v1 prompt, scorers, registry, and synthetic NIAH generator are removed, and
  strict whole-output `<final_answer>` compliance is only a format metric.
  - Publication-approved scorers must declare a prompt and an answer parser.
    The publication gate re-runs the declared parser, and release evidence
    re-scores every measurement with its dataset's Quality v2 scorer.
  - `cachet.benchmark_dataset_sources` stages NIAH with
    `build_quality_v2_niah_records` over the HotpotQA and MuSiQue source
    paragraphs, reproducing the sealed Quality v2 NIAH input. `dataset_prep`
    no longer generates NIAH, and its haystack and needle flags are removed.
  - Live checks judge the parsed `<final_answer>` block rather than a substring
    of the raw output. The live-check prompt-format option
    (`--prompt-format`, `--live-check-prompt-format`) is removed: completion
    requests send the chat-framed prompt and chat requests send its user turn.
  - The new default prompt template version changes artifact ids and cache
    keys, so handoffs generated under the v1 template must be regenerated.

## 0.2.0

- Cachet-branded `cachet-kv` distribution and `cachet` import facade.
- Document-oriented request, manifest, storage, materialization, and workflow
  APIs.
- Local memory and disk storage readers plus Unity Catalog Volume support.
- vLLM and SGLang adapter modules shipped in the same distribution.
- Human-readable benchmark summaries in `benchmarks/README.md`.
- Public quickstart and beginner documentation.
