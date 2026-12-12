# KV Packet Upstream Reproduction On Complete Datasets (Qwen3-4B)

Status: **pre-registered; runs pending.** This file fixes the protocol, the
shards, and the analysis before any GPU run. Results are added below them
without changing either.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)). The
[upstream reproduction](../kv-packet-upstream-reproduction/) ran upstream's
100-example configs and 500-example samples. This run evaluates every example
of each dataset's evaluation set with the same code, so each method's F1 no
longer depends on a sample.

## What Runs

Upstream's `run_eval.py`, unmodified, at `github.com/ChuangtaoChen-TUM/KVPacket`
branch `paper-artifact`, commit `abc8d2c72ef34e9dd4aafacb424f58fdbd72d534`, for
all three methods: full recompute, KV Packet, and no recompute. The configs are
upstream's `eval_config/qwen_3_4b/<dataset>/` files with only the model path and
`num_samples` changed.

| Dataset | Upstream source | Complete examples |
| --- | --- | ---: |
| HotpotQA | `hotpotqa/hotpot_qa` fullwiki, validation split | 7,405 |
| MuSiQue | `dgslibisey/MuSiQue`, validation split | 2,417 |
| NIAH | `simonjegou/ruler` 8192, test split: the half upstream holds out from adapter training, covering all 13 RULER tasks | 3,250 |
| Biography | `alex-karev/biographies` 10k after upstream's filter, test split: the half upstream holds out from adapter training | 4,952 |

The counts are the number of examples each upstream loader yields before it
stops, found by running the loaders on CPU. Model, environment, and hardware
are the reproduction's: `Qwen/Qwen3-4B-Instruct-2507` at revision
`cdbee75f17c01a7cc42f958dc650907174af0554` in bfloat16, an isolated virtualenv
from upstream's `requirements.txt` (torch 2.10.0+cu130, transformers 5.3.0), the
same NLTK `punkt_tab` digest, and Databricks AWS `g6e` (NVIDIA L40S) nodes.

## Shards

[`kvp_recorder.py`](kvp_recorder.py) and [`kvp_repro_job.py`](kvp_repro_job.py)
are the reproduction's harness with one change: example ranges. A shard
`START-END` sets `num_samples` to `END` and drops the first `START` examples
after generating them. Upstream's generators draw from seeded random state as
they go, so every example gets the same inputs as in an unsharded run. Records
are indexed from the start of the dataset. On CPU, a Biography shard `3-6`
reproduced positions 3 to 5 of an unsharded run, and those examples' input
hashes and KV Packet counts equal the reproduction's R100 and R500 records.

| Dataset | Shards |
| --- | --- |
| HotpotQA | `0-500`, then every 500 examples to `7000-7405` (15 shards) |
| MuSiQue | `0-500`, `500-1000`, `1000-1500`, `1500-2000`, `2000-2417` |
| NIAH | `0-500`, `500-1875`, `1875-3250` |
| Biography | `0-500`, `500-4952` |

The shards cover every example exactly once, and each shard runs all three
methods.

## Metrics And Statistics

- **Primary:** upstream's pooled F1 for each method and dataset, from the summed
  per-example true positives, false positives, and false negatives. This is the
  metric in upstream's result files and in the reproduction.
- **Secondary:** macro F1, the mean of per-example F1 `2·tp / (2·tp + fp + fn)`,
  which the paper reports beside pooled F1 in its expanded HotpotQA analysis.
- **Uncertainty:** example-level paired percentile bootstrap with 10,000
  resamples and seed 260413226, as in the reproduction, for each method's F1
  and for KV Packet − no recompute, KV Packet − full recompute, and full
  recompute − no recompute.
- **NIAH by RULER task:** each NIAH example's task, recovered by regenerating
  upstream's example order on CPU and matching input hashes, if every example
  matches.

## What Is Reported

`upstream_reproduction` is already `reproduced` on the reproduction's R500
decision, and this run makes no new decision. It reports:

1. each method's pooled and macro F1 with 95% intervals on every complete
   dataset;
2. whether KV Packet still beats no recompute on every dataset, with its
   interval above zero, and how far it is from full recompute;
3. the differences from the reproduction's R500 estimates and from upstream's
   100-example result files;
4. determinism: whether the `0-500` shards' counts equal R500's;
5. each shard's elapsed time, node type, and cluster-hours.

If KV Packet does not beat no recompute on a complete dataset, this README says
so, and `upstream_reproduction` is reviewed with the user rather than changed
automatically.

## Budget

Shards reserve cluster-hours under the reproduction's ledger workload,
`kv-packet-upstream-repro`, whose cap was raised from 50 to 140 for this run;
16.2 were used before it. The shards after the first 500 examples run first. The
`0-500` shards run last; if they would push the workload past its cap, their
counts come from R500 instead, which used the same code and environment, and
this README will say so.

## Amendment Before Results (2026-12-11)

The first shard to finish, HotpotQA `2500-3000`, failed: upstream's
`run_eval.py` raises `No documents retrieved for the query` on example 2572,
which has no paragraphs, and that stops the whole config. Ten of the 7,405
HotpotQA examples have no documents, at positions 2148, 2572, 3321, 4884, 5449,
5526, 5601, 5685, 6301, and 6972; MuSiQue, NIAH, and Biography have none. No
method can score them with upstream's code, so:

- the recorder now skips an example without documents in every method and
  writes a `skipped` row for it, and HotpotQA's complete scored set is 7,395
  examples, with the ten listed in the record;
- the shards whose ranges hold one of them (`2000-2500`, `2500-3000`,
  `3000-3500`, `4500-5000`, and the four from `5000-5500` to `6500-7000`) run
  with the new recorder, and shards that had already started on ranges
  without one keep the first recorder, whose output for those ranges is the
  same. The record names the recorder each shard used.

On CPU, a shard `2146-2150` recorded positions 2146, 2147, and 2149 with the same
input hashes as an unsharded run and one `skipped` row for 2148. No F1 had been
computed when this amendment was made.
