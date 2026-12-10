# Release Notes

## 0.3.1

Cachet 0.3.1 makes cold cache loads faster than prefill in the vLLM release
benchmark. Release runs now load with the `layerwise` cold-load strategy and 8
readers and drop payloads from the page cache before each request rather than
inside the measured load.

Median TTFT speedup of the cache arm over baseline prefill in the release runs
(BF16 handoffs, 54 rows per dataset, one request at a time, every cache load a
cold read from local disk):

| Dataset | L4, 0.3.0 | L4, 0.3.1 | A10G, 0.3.0 | A10G, 0.3.1 |
| --- | ---: | ---: | ---: | ---: |
| Biography | 0.66× | 1.01× | 0.71× | 1.01× |
| HotpotQA | 0.83× | 3.26× | 0.72× | 2.32× |
| MuSiQue | 0.84× | 3.32× | 0.71× | 2.25× |
| NIAH | 1.22× | 5.57× | 1.03× | 3.82× |

Highlights:

- experimental vLLM cold-load strategies (`split`, `pipelined`, `parallel`,
  `layerwise`) selected by `DOCUMENT_KV_COLD_LOAD_STRATEGY`;
- handoff chunk checksums (`--payload-chunk-checksums`) that bind each
  cold-load sidecar's chunk digests to the handoff;
- page-cache eviction by the benchmark runner before each request
  (`--evict-page-cache-before-requests`), with the vLLM provider attesting
  that each read starts cold (`DOCUMENT_KV_EVICT_PAGE_CACHE=external`);
- benchmark plans that record chunk checksums and build the sidecars and
  layer-major copies the strategies read.

Known limitations:

- the vLLM provider's default strategy stays `serial`: `parallel` and
  `layerwise` need handoffs with chunk checksums and a sidecar next to each
  payload, and `layerwise` doubles the handoffs' disk footprint;
- reusing each document's KV cache separately (Vanilla) still does not meet
  answer-quality non-inferiority on HotpotQA or MuSiQue in the sealed Quality
  v2 report;
- the serving profile is pinned to vLLM 0.30.0 and the validated SGLang
  provider profile; APIs are alpha and may change before a stable 1.0 release.

## 0.3.0

Cachet 0.3.0 moves the serving profile to vLLM 0.30.0 and makes Quality
Benchmark v2 the only answer-quality protocol.

Highlights:

- vLLM 0.30.0 (CUDA 12.9) serving profile with a hash-locked runtime shipped in
  the wheel; vLLM and SGLang handoffs carry registered artifact and token
  contracts;
- registered method framework with N-way evaluation arms, paired statistics,
  benchmark gates, a method scaffold, and a conformance checker;
- Quality v2 prompting, decoding, parsing, and scoring on every benchmark path,
  with NIAH staged as the natural-paragraph grid;
- sealed vLLM 0.30.0 campaign and Quality v2 records in `benchmarks/`, checked
  by `benchmarks/verify_sealed_records.py`;
- strict release bundles that re-verify the publication benchmark gate and
  record which model reviewed the release PR.

Breaking changes:

- the `document-kv-*` console scripts are removed; use the `cachet-*` names;
- the v1 prompt, scorers, and synthetic NIAH generator are removed, and the new
  prompt template changes artifact ids and cache keys, so handoffs generated
  under the v1 template must be regenerated;
- legacy modules, readers for older handoff and sidecar formats, and the
  `gpt55_review_*` PR-evidence fields are removed; see `CHANGELOG.md`.

Known limitations:

- the serving profile is pinned to vLLM 0.30.0 and the validated SGLang
  provider profile; newer engine releases need a fresh Databricks validation;
- APIs are alpha and may change before a stable 1.0 release.

## 0.2.0

Cachet 0.2.0 is the first public-facing alpha release candidate for document
KV-cache orchestration.

Highlights:

- install with `pip install cachet-kv`;
- import from `cachet`;
- run `python -m cachet.quickstart_local` or
  `python examples/quickstart_local.py` without cloud or GPU access;
- use memory/disk storage locally and advanced vLLM/SGLang adapters in serving
  environments;
- read current benchmark summaries from `benchmarks/README.md`.

Known limitations:

- local quickstart payloads are toy bytes, not real model KV tensors;
- production serving still requires a real model-aware generator and serving
  engine integration;
- APIs are alpha and may change before a stable 1.0 release.
