# `document_kv_cache`

This is the canonical implementation package for Cachet. It provides
document-namespaced modules that own the implementation while the branded
`cachet` package exposes the user-facing root and `cachet.<module>` import
surface.

Public submodules such as `document_kv_cache.benchmark_plan`,
`document_kv_cache.storage`, `document_kv_cache.storage_benchmark`, and
`document_kv_cache.workflow` are the canonical implementation modules with
`document_kv_cache.*` module identity. New documentation and examples should
prefer the Cachet aliases; benchmark evidence, Databricks runners, and
downstream jobs import this namespace directly.

The package root's `__all__` lists the document-owned public API for
`from document_kv_cache import *`, and the core runtime model layer uses
document-generic names throughout.

## Public Module Map

Public files in this package define the document-owned classes, functions,
records, and CLI targets.

- `admission.py` exposes pending GPU-memory admission controls.
- `adapter_scaffold.py` generates fail-closed native-probe delegate modules for
  backend-specific vLLM/SGLang adapter packages.
- `artifact_identity.py` defines immutable artifact, tokenizer, and runtime
  compatibility identities.
- `kv_scale_table.py` holds the fixed scale table behind one-byte `int8_scaled`
  payloads: calibration (`python -m cachet.kv_scale_table`), encoding in the
  generator, and decoding on the GPU in the vLLM provider.
- `attuner.py` merges a trained Attuner adapter into a base checkpoint with a
  sidecar naming the adapter and the merged files (`python -m cachet.attuner`),
  verifies merged checkpoints, and generates Attuner artifacts: the base model's
  Vanilla KV under a `reader_lora` adapter identity (`AttunerChunkGenerator`); see
  `docs/attuner.md`.
- `benchmark_plan.py` emits reproducible V1 dataset, benchmark, storage,
  native engine-probe, release-readiness sidecar, and release-evidence command
  plans. Its local and Databricks command-plan path is deliberately closed to
  the built-in V1 datasets and Quality v2 scorers; it does not import scorer
  plugins from user-provided module paths. Custom datasets and scorers use the programmatic
  `DatasetScorerRegistry` path through `run_openai_compatible_benchmark` and,
  when creating handoffs, the `scorer_registry` argument to
  `generate_benchmark_handoff_bundles`.
- `benchmark_handoffs.py` generates per-row Cachet handoff bundles from
  prepared benchmark JSONL, builds fail-closed `(dataset, example_id)` handoff
  manifests, carries optional SGLang HiCache page-key proof, and attaches those
  handoffs to prepared benchmark JSONL rows.
- `benchmark_handoff_bundles.py` is the `python -m` entry point for the
  handoff-bundle generation CLI used by reproducible benchmark plans.
- `benchmark_handoff_derivation.py` derives Attuner's, InfoFlow KV's, and CacheBlend's
  handoffs from Vanilla KV's over the same payload files, so a job that serves several
  of them generates the payloads once.
- `benchmark_gates.py` rejects benchmark publication without method identity,
  paired quality, and mechanically attested cache-state evidence.
- `benchmark_metrics.py` single-sources canonical latency, quality, and
  post-TTFT decode-throughput formulas.
- `benchmark_statistics.py` computes deterministic paired bootstrap confidence
  intervals for every dataset and cache arm.
- `benchmark_dataset_sources.py` stages public full-dataset benchmark sources
  into canonical V1 JSONL, builds the Quality v2 NIAH grid from the HotpotQA and
  MusiQue source paragraphs, and records source, split, count, and NIAH-builder
  provenance.
- `benchmark_plan_executor.py` runs command-plan JSON files for local or managed
  job runners and records source-plan SHA-256 provenance.
- `benchmark_runner.py` owns baseline and cache-arm execution against
  caller-provided or OpenAI-compatible engines.
- `benchmarks.py` owns V1 dataset specs, prompt partitioning, cache-prefix
  request helpers, the parse-then-score `DatasetScorer` contract, measurements,
  summaries, and baseline comparisons.
- `cache.py` exposes CPU and local-disk cache tiers.
- `databricks_engine_probe_job.py` emits a Databricks run payload for native
  vLLM/SGLang engine-probe evidence, including backend-specific delegate
  factory environment variables when generated target JSON asks built-in
  reserved probe factories to call downstream native adapters. Release-safe
  targets also run strict vLLM/SGLang runtime preflights before native probe
  execution.
- `databricks_job.py` emits the full V1 benchmark Databricks run payload,
  including optional non-secret generator runtime environment variables and
  native-probe delegate environment variables for benchmark plans that use
  Cachet's built-in vLLM/SGLang probe factories.
- `databricks_runs.py` stages small DBFS artifacts, dry-runs or performs
  stage-and-submit for a generated payload with one provenance sidecar, and
  checks/summarizes Databricks runs using environment variables, static
  `.databrickscfg` token profiles, or optional Databricks SDK-backed OAuth
  profiles. Its CLI can force static-token or SDK-backed profile resolution
  when Databricks CLI/OAuth profiles carry transient static tokens. It also
  provides a non-mutating auth-check command for launch readiness without
  recording tokens or user details, plus a stage-and-submit preflight flag that
  runs that check before DBFS uploads or run submission.
- `databricks_storage_benchmark_job.py` owns standalone storage-reader
  benchmark run payloads.
- `databricks_sglang_smoke_job.py` owns standalone Qwen3/SGLang live smoke run
  payloads that target AWS g5/g6 Databricks clusters.
- `databricks_vllm_smoke_job.py` owns standalone Qwen3/vLLM smoke run payloads.
- `dependency_freshness.py` emits release-governance evidence that direct
  package metadata pins are current, serving-profile runtime pins are exact,
  and any non-latest runtime or resolver-held transitive dependency has an
  explicit compatibility reason.
- `dataset_prep.py` owns Biography, HotpotQA, MusiQue, and staged Quality v2
  NIAH normalization into canonical benchmark JSONL.
- `engine.py` builds engine-ready payload handles from materialized KV.
- `engine_adapters.py` defines the external vLLM/SGLang adapter handoff and
  native-probe descriptor contracts.
- `engine_launch_config.py` builds and validates vLLM transfer-config and
  SGLang HiCache launch sidecars against the shared document-KV engine handoff
  contract. Generated vLLM sidecars include Cachet's built-in native provider
  factory so `DocumentKVConnector` is provider-backed by default.
- `engine_probe.py` executes a serialized handoff through a backend-owned native
  probe factory.
- `engine_protocol.py` defines validated KV layout, segment, and handle data
  structures.
- `github_governance.py` emits GitHub repository visibility, branch
  protection, merge-settings, auto-merge, and merged-branch cleanup status
  records for release-readiness evidence.
- `kv_packet.py` loads upstream KV Packet adapter files, computes one
  document's pre-RoPE KV with or without the adapter's header and trailer
  vectors, and generates KV Packet artifacts whose adapter slots are placeholder
  tokens in the served prompt (`KVPacketChunkGenerator`); see
  `docs/kv-packet.md`.
- `kvpack.py` writes and reads packed KV shard byte ranges.
- `live_server.py` owns the one-request live smoke check against an existing
  OpenAI-compatible serving endpoint, including validated Cachet handoff params
  for native vLLM/SGLang cache-arm requests.
- `manifest.py` defines manifest lookup and in-memory manifest storage.
- `materializer.py` loads planned chunks into merged or segmented payloads.
- `method_conformance.py` checks application method plugins and emits a
  machine-readable conformance record.
- `method_scaffold.py` generates fail-closed application method plugins.
- `methods.py` maps each benchmark method to its KV pre-computation (post-RoPE
  vs pre-RoPE, selective recompute) and serving connector through `MethodSpec` /
  `METHOD_SPECS`.
- `model_profiles.py` defines model attention geometry, portable JSON profile
  artifacts, and Qwen3 layout helpers.
- `models.py` defines cache keys, chunk references, request models, and
  materialization plans.
- `native_probe_factories.py` exposes reserved vLLM/SGLang native probe factory
  paths, delegate environment variables for backend-native adapters, and
  fail-closed backend environment diagnostics.
- `openai_compatible.py` owns the stdlib-only streaming benchmark engine for
  vLLM/SGLang OpenAI-compatible APIs.
- `planner.py` orders manifest chunks for runtime requests.
- `probe_fixtures.py` writes deterministic Qwen3 V1 adapter handoff fixtures
  for backend-native vLLM/SGLang connector development and probe debugging.
- `pr_evidence.py` emits and validates closed-schema, machine-checkable PR
  identity, traceability, Refactor-skill, and model review evidence for the
  project workflow; recursive directory validation skips only clean
  validation-summary sidecars.
- `quality_v2.py` defines Quality v2, the answer-quality protocol every
  benchmark path uses: Qwen3 chat framing, 256-token decoding, the versioned
  tolerant `<final_answer>` parser with strict format compliance reported
  separately, the default scorer registry, WikiBio references without `-lrb-`
  disambiguators, natural-text NIAH haystacks, and paired bootstrap
  non-inferiority scoring.
- `release_bundle.py` copies validated release evidence, optional benchmark
  plan execution records, Databricks run-status records, package wheels, and
  PR-evidence, release preflight, GitHub-governance, repository-hygiene, and
  native-probe factory diagnostics sidecars into a checksummed durable bundle;
  strict V1 mode requires the full release artifact set before publishing.
- `release_evidence.py` validates V1 benchmark, storage, and native engine-probe
  artifacts, including the pinned serving-engine package/version metadata.
- `reference_method.py` provides the CPU-only method extension and strict
  workflow conformance fixture; it is not model-quality evidence.
- `repository_hygiene.py` emits a release-readiness sidecar proving `.gitignore`
  coverage and absence of tracked or untracked generated/secret-like artifacts
  that Git exposes, plus README/package-docstring coverage for repository
  directories.
- `reuse_contract.py` separates persisted artifact encoding from typed reuse
  operations and concrete runtime KV layout.
- `rope.py` provides the shared rotate-half rotary-position-embedding helper
  (`apply_rope_to_keys`, `rope_cos_sin`) used for absolute pre-RoPE positioning.
- `selective_recompute.py` is the engine-independent contract of InfoFlow KV and
  CacheBlend: their fixed 15% selections, authenticated operation descriptors and
  handlers, and the generators that store Vanilla KV's bytes under each method's
  own artifact identity. The algorithms are in
  `vllm_kv_injection/selective_recompute.py`.
- `service.py` combines planning, materialization, admission, and engine handoff.
- `serving_env.py` records pinned one-engine-per-environment install profiles
  for vLLM and SGLang helpers.
- `sglang_runtime_preflight.py` exposes the Cachet-branded CLI wrapper for the
  strict installed-SGLang HiCache dynamic-backend and provider-factory
  preflight required before provider-backed native SGLang probes.
- `sglang_smoke.py` owns the self-contained Qwen3/SGLang Databricks live smoke
  that starts a pinned SGLang server, validates the dynamic HiCache provider,
  and runs the baseline OpenAI-compatible live check followed by a
  handoff-backed cache request whose prefix loads from HiCache storage.
  `--baseline-only` skips the cache request for server bring-up.
- `storage.py` provides Memory, Disk, Unity Catalog Volume, and routed range
  readers.
- `storage_benchmark.py` measures storage-reader latency and throughput.
- `template_resources.py` lists and extracts packaged templates.
- `transformers_generator.py` provides an optional Hugging Face Transformers
  `KVChunkGenerator` implementation for model-produced prefill KV payloads.
- `vllm_smoke.py` owns the self-contained Qwen3/vLLM Databricks smoke and
  prepared-mode handoff generation/coverage validation before vLLM startup.
- `vllm_wheel_repack.py` deterministically applies the reviewed E5M2 patches to
  the official vLLM 0.30.0 CUDA 12.9 wheel and emits a content-addressed,
  RECORD-verified wheel and build manifest.
- `vllm_runtime_contract_data.py` single-sources the vLLM V1 KV connector
  lifecycle contract shared by native-probe diagnostics and the vendored vLLM
  adapter package.
- `vllm_runtime_preflight.py` exposes the Cachet-branded CLI wrapper for the
  strict installed-vLLM contract plus layer-name mapping preflight required
  before provider-backed native vLLM probes.
- `workflow.py` coordinates optional training, cache generation, manifest
  registration, materialization, and serving preparation.

## Archived Campaign Modules

The vLLM 0.30.0 publication campaign machinery (GPU qualification,
publication freeze, handoff generation and closure, latency and full-score
execution, the campaign finalizer and table renderer, the Databricks
cluster-hour ledger, representative canaries, and the Quality v2 job runner) is
not packaged here. It is preserved, with its tests, at the
`vllm-0300-campaign-archive` tag, which is the source of truth for re-validating
the sealed records under `benchmarks/`.

## Console Scripts

The package installs these console scripts; each targets the `cachet.<module>`
facade of its implementation module:

- `cachet-benchmark-plan`
- `cachet-benchmark-handoffs`
- `cachet-benchmark-handoff-manifest`
- `cachet-benchmark-handoff-bundles`
- `cachet-native-probe-scaffold`
- `cachet-method-scaffold`
- `cachet-method-conformance`
- `cachet-run-benchmark-plan`
- `cachet-databricks-job`
- `cachet-databricks-runs`
- `cachet-storage-benchmark`
- `cachet-storage-benchmark-databricks-job`
- `cachet-templates`
- `cachet-release-evidence`
- `cachet-release-bundle`
- `cachet-pr-evidence`
- `cachet-dependency-freshness`
- `cachet-github-governance`
- `cachet-repository-hygiene`
- `cachet-serving-env`
- `cachet-native-probe-factories`
- `cachet-engine-probe`
- `cachet-engine-launch-config`
- `cachet-engine-probe-fixture`
- `cachet-engine-probe-databricks-job`
- `cachet-vllm-runtime-preflight`
- `cachet-sglang-runtime-preflight`
- `cachet-vllm-smoke`
- `cachet-vllm-smoke-databricks-job`
- `cachet-sglang-smoke`
- `cachet-sglang-smoke-databricks-job`

Built `cachet-kv` wheels install exactly the `cachet-*` commands listed above.

## Optional Extras

The package keeps Databricks and test dependencies optional but exactly pinned.
Use `databricks` for managed Databricks helpers and `test` for local
verification. The vendored adapter packages are included in the Cachet wheel,
but raw vLLM and SGLang runtimes are intentionally not Poetry extras because
their current dependency graphs conflict in one resolver. Install exactly one
serving runtime in an isolated environment. `serving_env.py` exposes the pinned
helper profiles used by smoke/probe jobs.

The branded `cachet` facade, canonical `document_kv_cache` implementation, and
vendored `vllm_kv_injection`/`sglang_kv_injection` adapters ship `py.typed`
markers so downstream type checkers can consume the inline type annotations
from installed wheels.

## Template Subfolders

`templates/` contains package-data templates retrievable from installed wheels.
The `templates/databricks/` subtree mirrors the repository Databricks Asset
Bundle templates for the full V1 benchmark, standalone storage benchmark,
native engine probe, and vLLM smoke jobs.
