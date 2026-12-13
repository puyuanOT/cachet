# Quality v2 On vLLM 0.30.0 With BF16: Vanilla KV And KV Packet

Status: **pre-registered; runs pending.** This file fixes the protocol, the
chunks, and the decision rule before any GPU run. Results are added below them
without changing either.

Evidence level: **publication** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)). The
[KV Packet vLLM canary](../kv-packet-vllm-canary/) passed KV Packet's engine
validation and live canary on 654 examples. This run measures KV Packet and
Vanilla KV against baseline prefill on the complete
[Quality v2](../vllm-0300-quality-v2/) protocol, in the canary's setting, and
decides KV Packet's `publication_evidence` lifecycle field.

## What Runs

The same examples, prompts, parser, scorers, and decoding as the sealed Quality
v2 report, which measured Vanilla KV with bitsandbytes 4-bit weights and
`fp8_e5m2` KV. Here weights and KV are BF16, the setting KV Packet's upstream
adapters were trained in and the canary validated.

| Field | Value |
| --- | --- |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 weights and handoffs |
| Engine | vLLM 0.30.0 with Cachet's connector, in the pinned serving environment (torch 2.13.0+cu129, transformers 5.12.1) |
| Hardware | Databricks AWS `g6.8xlarge` (one NVIDIA L4) per job |
| Harness | Cachet's vLLM release benchmark (`cachet-vllm-smoke` through `document_kv_cache.databricks_vllm_smoke_job`), from a Cachet wheel built at the commit that adds this file. Each job prepares one chunk, generates its handoffs, and serves baseline prefill and one cache arm, each from a fresh vLLM server, one request at a time, after one warmup request per arm |
| Loads | `layerwise` with 8 readers, each cache request's payload files evicted from the page cache before it is sent, payload cache off; every cache load is a cold read the provider attests, and the release benchmark's publication gate must pass |
| Prompt, decoding, scoring | Quality v2: one Qwen3 chat user turn, greedy decoding up to 256 tokens, the shared `<final_answer>` parser, and each dataset's publication-approved scorer |
| KV Packet adapters | Upstream's `packet_wrapper/qwen_3_4b/<dataset>/8_8.pt` at commit `abc8d2c72ef34e9dd4aafacb424f58fdbd72d534`, one per dataset, with the digests and method config digests in the [canary](../kv-packet-vllm-canary/) |

| Dataset | Role | Examples | Input SHA-256 |
| --- | --- | ---: | --- |
| HotpotQA | Headline | 7,405 | `c871d8536c48e8db5e39e2215ae5e9eb37260dbc4eb871816e2049f1863ae2dc` |
| MuSiQue | Headline | 2,417 | `f1404c3ccef4b1df8954525efc95f09ce26e4cbf39747372c06f452fd9d13c6a` |
| NIAH | Headline | 1,000 | `d6c2c9d988e1417c1434cc565602a4b2c4334f87808e96e7eed98caad69f2c39` |
| Biography | Diagnostic | 2,000 | `b18adf6bd29b9776465c34ddccbab02e2e0242544a9b26e76edf404cabcac1e0` |

These are the sealed report's inputs; the Biography diagnostic file was rebuilt
from its documented sampling rule and matches that digest byte for byte.

### Chunks And Jobs

[`campaign-plan.json`](campaign-plan.json) splits the inputs into 46 chunks,
each a byte-for-byte subset of its input, so that one chunk's handoffs, stored
three times for `layerwise` loads, fit one node's local disk:

| Dataset | Chunks | Rule |
| --- | ---: | --- |
| HotpotQA | 19 | Consecutive slices of 390 examples (the last 385) |
| MuSiQue | 8 | Consecutive slices of 303 examples (the last 296) |
| NIAH | 18 | One chunk per 8K cell, each 16K cell in two halves, each 32K cell in three thirds, in file order |
| Biography | 1 | All 2,000 examples |

Counted on CPU from each example's cached-prefix tokens, three copies of a
chunk's KV Packet handoffs need at most 535 GB (a 32K NIAH third), against
about 770 GB free on the node.

Every chunk runs twice: once with Vanilla KV and once with KV Packet as the
cache arm, 92 jobs in all. Each job serves its own baseline prefill, so each
method's report pairs it with the baseline from the same node.

On CPU, with the pinned tokenizer, all 12,822 examples passed handoff
generation's composition check for both Vanilla and KV Packet segments, and each
KV Packet prompt's tokens without the placeholder are exactly its logical
prompt's.

## Decision Rule

`publication_evidence` for KV Packet becomes `passed` if all four hold:

1. All 46 KV Packet jobs complete and pass the release benchmark's publication
   gate: arms isolated, and every cache request attests exactly one successful
   cold load.
2. Both arms of the KV Packet run score every protocol example, with no request
   errors: 7,405 HotpotQA, 2,417 MuSiQue, 1,000 NIAH, and 2,000 Biography.
3. Every KV Packet load covers its handoff's whole cached prefix.
4. The KV Packet report, sealed by `quality_v2_report_record` (the function that
   sealed the Vanilla report), validates, and its file digest and rendered
   README region pass [`../../verify_sealed_records.py`](../../verify_sealed_records.py).

The evidence level describes the strength of the evidence, not whether the
method is useful, so the decision does not depend on the report's verdicts. The
report publishes its Quality v2 non-inferiority verdicts (paired 95% interval
low at or above −0.02 against baseline prefill on HotpotQA, MuSiQue, and NIAH)
whatever they are. A job that fails for any reason other than AWS capacity is
rerun once with the same inputs; if it fails again, this README reports it and
the field is reviewed with the user before it changes.

### Reported Without Entering The Decision

- Both sealed reports: KV Packet against baseline prefill and Vanilla against
  baseline prefill, each with its primary and secondary metrics, paired 95%
  intervals, non-inferiority verdicts, answer format, NIAH cells, and the
  Biography reference split;
- KV Packet − Vanilla on each dataset, paired by example across the two runs,
  with a 95% bootstrap interval;
- how often the two runs' baseline prefill returned the same text;
- latency: each arm's median time to first token and time to completion, each
  cache arm's median TTFT speedup over its own job's baseline with a 95%
  bootstrap interval, and NIAH by context length;
- the cached slots each load injected, and each job's attempts and
  cluster-hours;
- a comparison with the sealed 4-bit, `fp8_e5m2` report on the same examples,
  which differs in setting and is descriptive only.

Paired intervals over examples use 10,000 bootstrap draws, as in the sealed
report.

## Budget

Runs reserve cluster-hours under the ledger workload `kv-packet-publication`,
capped at 125. A job that loses its cluster to AWS capacity is resubmitted. If a
run would exceed the cap, the remaining jobs do not run, and this README names
them.

## Amendment Before Any Run (2026-12-12)

The first plan split HotpotQA into 13 chunks of 570 examples and MuSiQue into 5
of 484. Before any job was submitted, a CPU count of every chunk's cached-prefix
tokens showed that three copies of a chunk's KV Packet handoffs would need up to
777 GB for MuSiQue and 718 GB for HotpotQA, more than or close to the node's
free disk. The plan now uses 19 HotpotQA chunks of 390 and 8 MuSiQue chunks of
303, so the run has 46 chunks and 92 jobs. Nothing else changed. The wheel is
the one built at the commit that added this file (SHA-256
`328a0a3d854ebc6a247030da7118cc2643b12e76227c93cce2d59829d6c1fcd9`), since the
amendment changes no code.
