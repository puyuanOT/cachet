# `vllm_kv_injection`

This package defines the vLLM-facing document KV-cache integration contract.

- `protocol.py` re-exports `KVLayout`, `KVSegment`, and `KVCacheHandle` from `cachet-kv`.
- `block_mapping.py` maps token spans and occurrence-aware document segment keys onto planned or already-reserved vLLM-style KV blocks.
- `connector.py` defines the payload-aware connector protocol and an in-memory test double.
- `paged_kv_copy.py` converts allocated vLLM physical blocks into slot mappings and copies materialized per-layer KV tensors into vLLM paged KV buffers.
- `vllm_adapter.py` converts a document `EngineReadyRequest` into connector reserve/inject/release calls and returns block mappings for a patched vLLM runtime.
- `vllm_dynamic_connector.py` exposes the vLLM V1 dynamic connector entrypoint and provider seam for materializing document KV into vLLM-owned paged buffers.
- `vllm_native_provider.py` supplies the first runtime-facing provider/factory and provider-backed native probe connector: it reads Cachet handoffs from vLLM `kv_transfer_params`, records block-aligned scheduler allocations (through a final partial block for complete-prefix methods such as KV Packet), verifies registered vLLM layer-name mappings, and synchronously loads materialized payload bytes into registered paged KV tensors.
- `cold_load.py` holds the experimental cold-load strategies that `DOCUMENT_KV_COLD_LOAD_STRATEGY` selects in the native provider (pipelined, parallel, and layer-wise reads; `layerwise` overlaps the load with the forward pass), and its `python -m vllm_kv_injection.cold_load` entry point writes the per-chunk digest sidecars and layer-major payload copies they read.
- `selective_recompute.py` holds the InfoFlow KV and CacheBlend algorithms: they choose a fixed share of a request's cached tokens, recompute them with full context, and overwrite their keys and values in place. It also adapts vLLM 0.30.0's Qwen3 modules and packed KV pages to them. The native provider runs it after a request's KV is injected and before vLLM's forward pass.
- `vllm_model_access.py` is the vLLM general plugin (`vllm.general_plugins` entry point `cachet`) that remembers, by weak reference, the model a worker loads, because vLLM gives a KV connector its pages but not its model. Only selective recomputation uses it.
- `vllm_runtime_contract.py` documents the vLLM V1 KV connector lifecycle that
  a native patched runtime must implement around the shared document handoff and
  can emit an installed-runtime drift diagnostic before native probe launches.
- `vllm_runtime_preflight.py` combines the installed-vLLM contract diagnostic
  with the provider layer-name mapping record into the strict preflight that
  must pass before provider-backed native probe launches.
- `vllm_transfer_config.py` builds the vLLM launch config shape for a patched connector while reserving `document_kv.*` handoff keys; Cachet's `engine_launch_config build-vllm` facade emits the same built-in native provider factory by default.

Keep this package close to vLLM internals and free of document retrieval, cache storage, CPU assembly, scheduling, or LoRA routing logic.
