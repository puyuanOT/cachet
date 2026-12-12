# KV Packet Upstream Reproduction On Complete Datasets (Qwen3-4B)

Status: **complete.** The protocol, shards, and analysis below were committed in
`9a65ccfe01fee73166bdd2982db0d1b1db138f30` before any GPU run. They are
unchanged except for one [amendment](#amendment-before-results-2026-12-11),
made before any F1 was computed, and the [results](#results) follow them.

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

## Results

All 25 shards completed. Every example was scored except the ten HotpotQA
examples without documents that the amendment skips. The evidence record is
[`kv-packet-upstream-complete.json`](kv-packet-upstream-complete.json)
(`closed_record_sha256`
`47dd4631300fc4d91a52ff439c6851f2c0df5944d26451116d475a8ee4729429`). Like the
reproduction's record, it keeps each example's counts and the first 16 hex
characters of the SHA-256 of its inputs, but no prompts, documents, answers, or
model output. [`verify_complete.py`](verify_complete.py) recomputes every F1,
every interval, and every comparison below from those counts, and checks that
the shards cover each dataset exactly once:

```bash
python benchmarks/appendix/kv-packet-upstream-complete/verify_complete.py
```

### Each Method's F1

Pooled F1, the primary metric, with 95% paired bootstrap intervals:

| Dataset | Scored examples | Full recompute | KV Packet | No recompute |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 7,395 | 0.268 [0.257, 0.280] | 0.297 [0.287, 0.308] | 0.149 [0.142, 0.156] |
| MuSiQue | 2,417 | 0.267 [0.247, 0.288] | 0.152 [0.136, 0.168] | 0.069 [0.059, 0.080] |
| NIAH | 3,250 | 0.601 [0.567, 0.637] | 0.435 [0.407, 0.464] | 0.208 [0.195, 0.222] |
| Biography | 4,952 | 0.967 [0.959, 0.974] | 0.851 [0.839, 0.863] | 0.197 [0.187, 0.206] |

Macro F1:

| Dataset | Scored examples | Full recompute | KV Packet | No recompute |
| --- | ---: | ---: | ---: | ---: |
| HotpotQA | 7,395 | 0.398 [0.388, 0.409] | 0.370 [0.360, 0.380] | 0.220 [0.211, 0.228] |
| MuSiQue | 2,417 | 0.201 [0.186, 0.216] | 0.111 [0.100, 0.123] | 0.054 [0.047, 0.062] |
| NIAH | 3,250 | 0.851 [0.841, 0.861] | 0.732 [0.719, 0.745] | 0.487 [0.472, 0.502] |
| Biography | 4,952 | 0.983 [0.980, 0.986] | 0.853 [0.844, 0.863] | 0.202 [0.193, 0.211] |

### KV Packet Against No Recompute And Full Recompute

Paired differences in pooled F1, computed before rounding:

| Dataset | KV Packet − no recompute | KV Packet − full recompute | Full recompute − no recompute |
| --- | ---: | ---: | ---: |
| HotpotQA | +0.148 [+0.139, +0.158] | +0.029 [+0.018, +0.041] | +0.119 [+0.108, +0.130] |
| MuSiQue | +0.083 [+0.064, +0.102] | −0.115 [−0.136, −0.095] | +0.198 [+0.176, +0.221] |
| NIAH | +0.227 [+0.196, +0.260] | −0.167 [−0.205, −0.128] | +0.393 [+0.356, +0.432] |
| Biography | +0.654 [+0.640, +0.668] | −0.116 [−0.129, −0.102] | +0.770 [+0.758, +0.782] |

The same differences in macro F1:

| Dataset | KV Packet − no recompute | KV Packet − full recompute | Full recompute − no recompute |
| --- | ---: | ---: | ---: |
| HotpotQA | +0.150 [+0.140, +0.160] | −0.028 [−0.037, −0.020] | +0.179 [+0.169, +0.189] |
| MuSiQue | +0.057 [+0.044, +0.070] | −0.090 [−0.105, −0.074] | +0.147 [+0.131, +0.163] |
| NIAH | +0.245 [+0.229, +0.261] | −0.119 [−0.129, −0.109] | +0.364 [+0.348, +0.380] |
| Biography | +0.651 [+0.639, +0.664] | −0.130 [−0.139, −0.120] | +0.781 [+0.771, +0.791] |

KV Packet beats no recompute on every complete dataset, and every interval lies
above zero in both metrics. The closest is MuSiQue, at +0.083 [+0.064, +0.102]
in pooled F1.

Against full recompute, KV Packet is lower on MuSiQue, NIAH, and Biography in
both metrics, with every interval below zero. On HotpotQA the two metrics
disagree: KV Packet is 0.029 higher in pooled F1 and 0.028 lower in macro F1.
Full recompute has the higher recall (0.389 against 0.342) but also writes more
tokens that are not in the answer: 27,536 false positives against KV Packet's
17,501. Thirty-three of its answers have more than 50 (at most 213),
while no KV Packet answer has more than 47. Pooled F1 sums those tokens over
the whole dataset, which lowers full recompute's pooled precision to 0.205
against KV Packet's 0.263. Macro F1 averages each example's F1, so a long
answer counts as one example however many extra tokens it has.

### Against R500 And Upstream's 100 Examples

Pooled F1 on the complete dataset minus R500's, and minus upstream's
100-example result files:

| Dataset | Full recompute | KV Packet | No recompute |
| --- | ---: | ---: | ---: |
| HotpotQA | +0.000 / −0.046 | +0.019 / +0.002 | +0.014 / +0.013 |
| MuSiQue | +0.005 / −0.070 | +0.001 / −0.055 | +0.014 / −0.027 |
| NIAH | +0.041 / +0.045 | +0.055 / −0.125 | +0.010 / +0.010 |
| Biography | +0.016 / −0.015 | +0.000 / +0.002 | −0.011 / +0.011 |

Every complete-dataset F1 is within 0.02 of R500's except NIAH full recompute
(+0.041) and KV Packet (+0.055). Against upstream's 100-example result files,
the largest differences are NIAH KV Packet (−0.125: 0.435 against upstream's
0.559), MuSiQue full recompute (−0.070), and MuSiQue KV Packet (−0.055); every
other cell is within 0.046. The NIAH KV Packet gap is the one R500 showed
(−0.180), narrower but still the largest.

### Determinism

The four `0-500` shards fit within the cap, so no counts came from R500. Their
per-example counts equal R500's for all 500 examples in all 12 dataset and
method cells. The sharded harness, the amended recorder, and this run's
environment therefore reproduce R500 exactly on its examples.

### NIAH By RULER Task

Every NIAH example's input hash matched upstream's regenerated example order,
so each example has its RULER task. Pooled F1 by task:

| Task | Examples | Full recompute | KV Packet | No recompute |
| --- | ---: | ---: | ---: | ---: |
| `cwe` | 261 | 0.297 | 0.180 | 0.279 |
| `fwe` | 245 | 0.829 | 0.778 | 0.883 |
| `niah_multikey_1` | 261 | 0.992 | 0.862 | 0.314 |
| `niah_multikey_2` | 243 | 1.000 | 0.778 | 0.158 |
| `niah_multikey_3` | 257 | 0.992 | 0.827 | 0.655 |
| `niah_multiquery` | 224 | 1.000 | 0.920 | 0.065 |
| `niah_multivalue` | 255 | 0.997 | 0.699 | 0.064 |
| `niah_single_1` | 241 | 1.000 | 1.000 | 0.864 |
| `niah_single_2` | 247 | 1.000 | 0.992 | 0.033 |
| `niah_single_3` | 256 | 1.000 | 1.000 | 0.795 |
| `qa_1` | 244 | 0.316 | 0.217 | 0.190 |
| `qa_2` | 245 | 0.477 | 0.312 | 0.152 |
| `vt` | 271 | 0.963 | 0.598 | 0.263 |

KV Packet is within 0.01 of full recompute on the three single-needle tasks
and below it on every other task. Variable tracking (`vt`) has the largest gap,
0.598 against 0.963, followed by multi-value retrieval, 0.699 against 0.997.
On the two word-aggregation tasks, `cwe` and `fwe`, no recompute scores above
KV Packet (0.279 against 0.180, and 0.883 against 0.778), and on `fwe` above
full recompute too.

### Shards And Cost

| Dataset | Shard | Recorder | Evaluation hours | Attempts | Cluster-hours |
| --- | --- | --- | ---: | ---: | ---: |
| HotpotQA | `0-500` | amended | 5.29 | 1 | 5.38 |
| HotpotQA | `500-1000` | first | 5.11 | 1 | 5.40 |
| HotpotQA | `1000-1500` | first | 5.17 | 1 | 5.55 |
| HotpotQA | `1500-2000` | first | 4.90 | 1 | 5.23 |
| HotpotQA | `2000-2500` | amended | 5.04 | 2 | 5.77 |
| HotpotQA | `2500-3000` | amended | 4.94 | 2 | 5.47 |
| HotpotQA | `3000-3500` | amended | 5.09 | 2 | 5.81 |
| HotpotQA | `3500-4000` | first | 5.24 | 1 | 5.45 |
| HotpotQA | `4000-4500` | first | 4.99 | 1 | 5.31 |
| HotpotQA | `4500-5000` | amended | 5.06 | 2 | 5.51 |
| HotpotQA | `5000-5500` | amended | 5.13 | 1 | 5.46 |
| HotpotQA | `5500-6000` | amended | 5.08 | 1 | 5.26 |
| HotpotQA | `6000-6500` | amended | 5.14 | 1 | 5.37 |
| HotpotQA | `6500-7000` | amended | 4.98 | 1 | 5.08 |
| HotpotQA | `7000-7405` | amended | 4.26 | 1 | 4.35 |
| MuSiQue | `0-500` | amended | 3.78 | 1 | 3.87 |
| MuSiQue | `500-1000` | amended | 3.85 | 1 | 3.95 |
| MuSiQue | `1000-1500` | amended | 3.82 | 1 | 3.90 |
| MuSiQue | `1500-2000` | amended | 3.93 | 1 | 4.01 |
| MuSiQue | `2000-2417` | amended | 3.23 | 1 | 3.32 |
| NIAH | `0-500` | amended | 1.42 | 1 | 1.50 |
| NIAH | `500-1875` | amended | 3.89 | 1 | 3.98 |
| NIAH | `1875-3250` | amended | 3.85 | 1 | 3.95 |
| Biography | `0-500` | amended | 0.50 | 1 | 0.58 |
| Biography | `500-4952` | amended | 4.49 | 1 | 4.58 |

Every shard ran on one L40S (`g6e.2xlarge`), and none hit a capacity failure.
Evaluation hours are the time the recorder took to run `run_eval.py` for all
three methods, model loading included. The five
HotpotQA shards that had started before the amendment and hold no example
without documents ran the first recorder (SHA-256 `42612fa9…`); the other 20
ran the committed, amended one (`45b8724d…`). Four HotpotQA shards took two
attempts: `2500-3000` failed on example 2572, which led to the amendment, and
`2000-2500`, `3000-3500`, and `4500-5000` were stopped to rerun with the
amended recorder. Their cluster-hours include the first attempts.

The complete run used 114.04 cluster-hours. The ledger workload
`kv-packet-upstream-repro` stands at 130.21 of its 140, including the
reproduction's 16.17.

For every shard and method, the shard's per-example counts give the F1 in the
result file that upstream's `run_eval.py` wrote, and `verify_complete.py`
checks this.

Every shard ran on driver 580.196.07 with torch 2.10.0+cu130, transformers
5.3.0, uv-managed CPython 3.12.16, and the reproduction's model, dataset, and
`punkt_tab` revisions. Their `pip freeze` output is identical, with SHA-256
`62570f39aa46a94839a8bf596bb1e1c3d37a2080ecb9d65fa6dc405ccaf989d6`. It differs
from the reproduction's in one package: filelock 4.5.1 instead of 4.5.0, a
transitive dependency that upstream's `requirements.txt` does not pin. The
determinism check shows that it changed no count.
