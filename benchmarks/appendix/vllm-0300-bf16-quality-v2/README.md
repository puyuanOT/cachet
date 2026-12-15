# Quality v2 On vLLM 0.30.0 With BF16: Vanilla KV And KV Packet

Status: **complete; `publication_evidence` passed.** The protocol, the chunks,
and the decision rule below were committed in
`bd2af3501c57f08800ddd64327bb7b86e4321d1f`, amended before any run in
`d31393de65b53966c9fd5c7c4b8d1402ec52fc4c`, and are otherwise unchanged; the
[results](#results) follow them.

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

## Results

Decision: `publication_evidence`: **passed**. All 92 jobs completed and passed
their checks on the first attempt that got a node. Three pilot jobs (KV Packet
on `hotpotqa-00` and `musique-00`, Vanilla on `musique-00`) lost their cluster
to AWS capacity before running and ran again unchanged; no job failed for any
other reason, so none was rerun. The run used 93.96 of its 125 cluster-hours
(46.15 for KV Packet and 47.81 for Vanilla), including 0.91 hours spent waiting
on the three lost clusters.

| File | Contents |
| --- | --- |
| [`quality-v2-report-kv-packet.json`](quality-v2-report-kv-packet.json) | The sealed Quality v2 report of KV Packet against its jobs' full prefill; `closed_record_sha256` `6b77b2c4b6ef3e1e2690573d33e1be207ee1c19edd12a747c058c07266cc33aa` |
| [`quality-v2-report-vanilla.json`](quality-v2-report-vanilla.json) | The sealed Quality v2 report of Vanilla KV against its jobs' full prefill; `closed_record_sha256` `97fba1b6db0502c93f1464688dfb2174ceaad141a60ab373b09f6fde4dce222a` |
| [`kv-packet-vanilla-paired.json`](kv-packet-vanilla-paired.json) | The per-example record that pairs the two runs, with each job's checks, attempts, and cluster-hours and the decision; `closed_record_sha256` `f776809a4c1ce466c0c94b6b056b9fea6ef886f794cd965c222882e9e36211ec` |
| [`verify_bf16_quality_v2.py`](verify_bf16_quality_v2.py) | Recomputes the paired record's statistics and the decision |

Both reports were sealed by `quality_v2_report_record`, and their tables are
rendered in the [benchmark root](../../README.md#quality-v2-with-bf16-vanilla-kv-and-kv-packet),
which also holds the paired KV Packet − Vanilla and latency tables. Each
report's `execution` lists every chunk's job, attempts, and the SHA-256 of its
raw benchmark, gate, and plan-execution files, which are not published. The
paired record keeps, for each example and arm, the primary score (and the
secondary F1 on HotpotQA and MuSiQue), both latencies, whether the two runs'
full prefill returned the same text, and the slots each cache load injected and
its handoff holds. It has no prompts, documents, answers, or model output. The
verifier checks that the record's rows reproduce both reports' means and
recomputes everything else:

```bash
python benchmarks/verify_sealed_records.py
python benchmarks/appendix/vllm-0300-bf16-quality-v2/verify_bf16_quality_v2.py
```

### Decision Criteria

1. **Gate: passed.** All 46 KV Packet jobs passed the release benchmark's
   publication gate, with each of the 12,822 cache requests attesting exactly
   one successful cold load.
2. **Every example scored: passed.** Both arms of the KV Packet run scored
   7,405 HotpotQA, 2,417 MuSiQue, 1,000 NIAH, and 2,000 Biography examples with
   no request errors. So did both arms of the Vanilla run.
3. **Whole cached prefix: passed.** Every one of the 12,868 KV Packet loads,
   warmups included, started at slot 0 and ended at its handoff's last slot; in
   12,081 of them the prefix ended inside a 16-token block, which the provider
   wrote itself. Every Vanilla load covered each whole block of its handoff and
   left the rest to vLLM, as designed.
4. **Sealed: passed.** The KV Packet report validates, and
   `verify_sealed_records.py` pins its file digest and its rendered README
   region.

### Results Reported Outside The Decision

Neither method meets the non-inferiority margin on HotpotQA or MuSiQue, and
both meet it on NIAH. KV Packet beats Vanilla on every dataset, by +0.137
[+0.127, +0.147] exact match on HotpotQA and +0.076 [+0.065, +0.088] on
MuSiQue, closing 43% and 44% of Vanilla's gap to full prefill. All NIAH misses
are correct needle values written inside a sentence (13 and 14 for the two runs'
full prefill, 11 for Vanilla, none for KV Packet). The benchmark root has the
full tables.

Full prefill returned the same text in both runs for 7,231 of 7,405 HotpotQA,
2,213 of 2,417 MuSiQue, 999 of 1,000 NIAH, and all 2,000 Biography examples.
KV Packet's handoffs held exactly 16 slots per document more than Vanilla's for
every example: 159 per HotpotQA example and 320 per MuSiQue example on average.

Compared with the sealed 4-bit, `fp8_e5m2` report on the same examples. The
settings differ in weights, KV precision, and harness, so this is descriptive
only:

| Dataset | Metric | 4-bit full prefill | 4-bit Vanilla KV | BF16 full prefill, Vanilla job | BF16 Vanilla KV | BF16 full prefill, KV Packet job | BF16 KV Packet |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HotpotQA | Exact match | 0.462 | 0.187 | 0.496 | 0.179 | 0.496 | 0.316 |
| MuSiQue | Answer exact match, alias-max | 0.182 | 0.008 | 0.185 | 0.012 | 0.183 | 0.088 |
| NIAH | Exact-value accuracy | 1.000 | 1.000 | 0.986 | 0.989 | 0.987 | 1.000 |
| Biography | Exact match | 0.076 | 0.078 | 0.077 | 0.078 | 0.077 | 0.093 |
