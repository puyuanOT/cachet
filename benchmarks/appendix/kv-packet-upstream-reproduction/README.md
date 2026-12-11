# KV Packet Upstream Reproduction (Qwen3-4B)

Status: **complete; `reproduced`.** The protocol and pass criteria below were
committed in `b45242e710348cd5591815b54dbc5646cb90974d` before any GPU run and
are unchanged; the [results](#results) follow them.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)). This is step 1
of the
[OpenTable GPU escalation path](../../../docs/adding-a-kv-method.md#opentable-gpu-escalation-path):
reproduce the author's documented result with the author's code before Cachet
defines any KV Packet contract. It makes no claim about a Cachet serving path,
and its F1 is upstream's metric, not a Quality v2 scorer.

## What Is Reproduced

KV Packet ([arXiv 2604.13226](https://arxiv.org/abs/2604.13226)) wraps each
independently cached document in trained header and trailer soft tokens so the
caches can be concatenated without recomputation. For
`Qwen/Qwen3-4B-Instruct-2507`, upstream reports F1 on 100 examples per dataset:

| Dataset | Full recompute | KV Packet | No recompute |
| --- | ---: | ---: | ---: |
| HotpotQA | 0.314 | 0.296 | 0.137 |
| MuSiQue | 0.337 | 0.207 | 0.096 |
| Biography | 0.981 | 0.849 | 0.185 |
| NIAH | 0.556 | 0.559 | 0.198 |

These are the `f1` values in upstream's own result files,
`eval_config/qwen_3_4b/<dataset>/eval_results/<method>_result.json`.

## Fixed Setting

| Field | Value |
| --- | --- |
| Upstream code | `github.com/ChuangtaoChen-TUM/KVPacket`, branch `paper-artifact`, commit `abc8d2c72ef34e9dd4aafacb424f58fdbd72d534` (MIT) |
| Entry point | Upstream `run_eval.py`, unmodified, with `--overwrite --debug` |
| Configs | Upstream `eval_config/qwen_3_4b/<dataset>/{_default,full_recompute,kv_packet,no_recompute}.json` |
| Adapters | Upstream `packet_wrapper/qwen_3_4b/<dataset>/8_8.pt` (8 header and 8 trailer vectors), as each `kv_packet.json` names |
| Model | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`, bfloat16 |
| Datasets | Hugging Face `hotpotqa/hotpot_qa` (fullwiki validation), `dgslibisey/MuSiQue` (validation), `alex-karev/biographies` (10k, upstream's test half), and `simonjegou/ruler` (8192, upstream's test half), which upstream calls NIAH; revisions are recorded at run time |
| Environment | Isolated virtualenv installed from upstream's `requirements.txt` (torch 2.10.0, transformers 5.3.0), not a Cachet dependency. NLTK's `punkt_tab` data is pre-installed because upstream's NIAH sentence splitter needs it under nltk 3.9.3 |
| Hardware | Databricks single-node AWS `g6e` (NVIDIA L40S, 48 GB) |
| Decoding | Upstream's: greedy, with `max_new_tokens` 512, 256, 32, and 128 for HotpotQA, MuSiQue, Biography, and NIAH |

Only two config fields change. `model.model_path` points at a local snapshot of
the pinned model revision, as upstream's README instructs, and the larger-sample
runs change `dataset.num_samples`. Nothing else in upstream's configs or code
changes.

A recorder wraps the cache-combination function that upstream's `run_eval.py`
calls for each example, so the evidence keeps each example's true-positive,
false-positive, and false-negative counts. It passes every argument and result
through unchanged.

## Metric And Uncertainty

F1 is upstream's: token-level precision and recall pooled over all examples
(summed per-example true positives, false positives, and false negatives) after
upstream's per-dataset answer post-processing. It is not a per-example average.

Uncertainty comes from an example-level paired bootstrap with 10,000 resamples
and a fixed seed. Each resample draws example indices with replacement and
recomputes every arm's pooled F1 from the drawn examples' counts; intervals are
the 2.5th and 97.5th percentiles. Paired differences use the same draws for both
arms.

## Runs

- **R100:** upstream's 100-example configs (seed 42) on all four datasets with
  all three methods.
- **R500:** the same configs with `dataset.num_samples` set to 500. Each
  upstream loader draws examples in a fixed seeded order, so R100's examples are
  R500's first 100; a CPU check confirmed this for all four datasets before the
  runs.
- Further runs, such as an R100 rerun or samples beyond 500, are reported but do
  not enter the decision.

## Pass Criteria

KV Packet's `upstream_reproduction` becomes `reproduced` only if all three
criteria hold:

1. **Execution:** all 12 R100 configs and all 12 R500 configs complete with
   upstream's `run_eval.py`, and every example is scored.
2. **Agreement with upstream's result files:** in R100, every dataset and
   method F1 is within 0.10 of upstream's value above.
3. **KV Packet clearly beats no recompute:** on every dataset, the R100
   difference F1(KV Packet) − F1(no recompute) is positive, and the R500 paired
   bootstrap 95% interval of that difference lies entirely above zero.

Reported without entering the decision: R500 F1 against upstream's 100-example
values, the KV Packet minus full-recompute difference with its interval, and how
many R100 examples score identically in R500 and in any rerun.

If a criterion fails, `upstream_reproduction` stays `not_reproduced`, and the
results are still recorded here.

## Results

Decision: **`reproduced`**; all three criteria pass. The evidence record is
[`kv-packet-upstream-reproduction.json`](kv-packet-upstream-reproduction.json)
(`closed_record_sha256`
`05e69701f9fa8071f5b580922831424a6bbf9cce3f6e6457c33fc01cdddae411`). It keeps
each example's counts and a SHA-256 of its inputs, but no prompts, documents,
answers, or model output.
[`verify_reproduction.py`](verify_reproduction.py) recomputes every F1, every
interval, and the decision from those counts:

```bash
python benchmarks/appendix/kv-packet-upstream-reproduction/verify_reproduction.py
```

### R100 Against Upstream's Result Files

F1 on upstream's 100-example configs. Parentheses give upstream's value and the
difference, computed before rounding.

| Dataset | Full recompute | KV Packet | No recompute |
| --- | ---: | ---: | ---: |
| HotpotQA | 0.222 (0.314, −0.092) | 0.276 (0.296, −0.020) | 0.144 (0.137, +0.008) |
| MuSiQue | 0.315 (0.337, −0.022) | 0.206 (0.207, −0.001) | 0.081 (0.096, −0.015) |
| Biography | 0.981 (0.981, +0.000) | 0.844 (0.849, −0.005) | 0.211 (0.185, +0.026) |
| NIAH | 0.583 (0.556, +0.027) | 0.460 (0.559, −0.099) | 0.175 (0.198, −0.023) |

All 12 cells are within the 0.10 tolerance. Recall is within 0.035 of upstream's
in every cell, so the two largest gaps, NIAH KV Packet and HotpotQA full
recompute, come from precision. A few answers ran long. One HotpotQA
full-recompute answer parses to 158 tokens, and pooled F1 counts every extra
token.

### R500, The Decision Sample

F1 on 500 examples per dataset, with 95% paired bootstrap intervals. Differences
are computed before rounding.

| Dataset | Full recompute | KV Packet | No recompute | KV Packet − no recompute | KV Packet − full recompute |
| --- | ---: | ---: | ---: | ---: | ---: |
| HotpotQA | 0.268 [0.225, 0.316] | 0.278 [0.239, 0.321] | 0.136 [0.112, 0.161] | +0.143 [+0.108, +0.180] | +0.010 [−0.036, +0.055] |
| MuSiQue | 0.262 [0.219, 0.307] | 0.151 [0.117, 0.186] | 0.055 [0.036, 0.076] | +0.096 [+0.059, +0.134] | −0.111 [−0.155, −0.069] |
| Biography | 0.951 [0.918, 0.978] | 0.851 [0.811, 0.886] | 0.208 [0.178, 0.239] | +0.643 [+0.597, +0.688] | −0.100 [−0.143, −0.058] |
| NIAH | 0.560 [0.481, 0.655] | 0.379 [0.324, 0.451] | 0.198 [0.170, 0.233] | +0.181 [+0.117, +0.255] | −0.181 [−0.277, −0.087] |

KV Packet beats no recompute on every dataset, and every interval lies above
zero; the closest is MuSiQue at +0.096 [+0.059, +0.134].

Against full recompute:
- **HotpotQA:** KV Packet is level.
- **MuSiQue and Biography:** KV Packet is 0.111 and 0.100 lower (0.109 and
  0.137 in R100), close to the gaps in upstream's own 100-example results
  (0.130 and 0.133).
- **NIAH:** KV Packet is 0.181 lower, although upstream's 100 examples showed
  parity (0.559 against 0.556). In R100 the gap is −0.123 [−0.281, +0.075],
  which cannot rule out parity, but at 500 examples both KV Packet's precision
  (0.284 against 0.450) and its recall (0.572 against 0.739) are lower. This
  does not enter the criteria, but it is the main way these results differ
  from upstream's.

### Criteria

1. **Execution: passed.** All 12 R100 configs and all 12 R500 configs completed,
   and every example was scored.
2. **Agreement with upstream's result files: passed.** The largest R100
   deviation is 0.099 (NIAH KV Packet).
3. **KV Packet clearly beats no recompute: passed.** The R100 differences range
   from +0.125 to +0.633, and the lowest R500 interval bound is +0.059.

### Reported Checks

- **R500 against upstream's 100-example values:** every cell is within 0.075
  except NIAH KV Packet (−0.180).
- **Determinism:** every R100 example's counts were identical in R500, in all
  12 cells, with this environment (`pip freeze` SHA-256 `ed4fc12a…`, driver
  580.196.07, L40S). That includes MuSiQue and NIAH, whose R500 ran on a
  `g6e.4xlarge` instead of R100's `g6e.2xlarge`, with the same GPU. The gaps
  from upstream's files are therefore systematic rather than run-to-run noise.
  They may come from the environment or from code: upstream's Qwen3-4B result
  files lack the `num_orig_tokens` and `num_wrapped_tokens` fields that the
  pinned `run_eval.py` writes, and its MuSiQue results were committed before
  its MuSiQue loader, so they predate the published code.
- **Upstream's own TTFT measurement:** this is Transformers on an L40S, given
  for reference only and not a Cachet serving latency. KV Packet's timer starts
  after the document caches are built, so it covers their re-rotation and the
  question's forward pass. Full recompute's timer covers prefill of the whole
  prompt. In R500, KV Packet's first token took 0.05 s on every dataset; full
  recompute's took 0.04–0.17 s on the three QA datasets and 1.00 s on NIAH's
  roughly 8K-token contexts.

### Runs And Cost

| Run | Datasets | Databricks run | Node | Cluster-hours |
| --- | --- | --- | --- | ---: |
| R100 | All four | `1024648698471532` | `g6e.2xlarge` | 2.42 |
| R500 | Biography | `179160056198617` | `g6e.2xlarge` | 0.68 |
| R500 | MuSiQue, NIAH | `89226408394020` | `g6e.4xlarge` | 5.44 |
| R500 | HotpotQA | `831349241671496` | `g6e.2xlarge` | 5.47 |

The ledger workload `kv-packet-upstream-repro` used 16.2 of its 50
cluster-hours. That total includes 2.2 hours spent by six attempts that waited
for L40S capacity and never started. Run IDs are supplementary provenance; the
raw outputs stay on the team's Databricks Volume.

All four jobs ran on driver 580.196.07 with torch 2.10.0+cu130, transformers
5.3.0, and uv-managed CPython 3.12.16. Their `pip freeze` output is identical,
with SHA-256
`ed4fc12a31f1248f7cf57b74e1f591639c0c55f6165a1bc06811e1f592d5bf96`.

Databricks marks the R100 and Biography R500 runs failed with the error
`SystemExit: 0`: Runtime 19.x runs Python tasks under IPython, which reports the
job's final `SystemExit(0)` as an error. Their job status shows every config
complete. The later jobs exit without raising and show success.

### Harness

The two scripts that ran upstream's code are committed beside the record, and
`verify_reproduction.py` checks their SHA-256 against it:

- [`kvp_recorder.py`](kvp_recorder.py) runs upstream's `run_eval.py` with
  `runpy` after wrapping the cache-combination function it calls for each
  example. The wrapper returns upstream's result unchanged and records its
  counts. It also replaces the answer post-processing callback with a wrapper
  that calls the original and returns its result, so it can log the parsed
  answer to the private output.
- [`kvp_repro_job.py`](kvp_repro_job.py) is the Databricks job. It verifies the
  upstream archive and the recorder by SHA-256, builds the virtualenv from
  upstream's `requirements.txt`, snapshots the pinned model, writes the
  configs, and runs the recorder for each dataset.

Four versions of the job script ran. None changes how `run_eval.py` is invoked
beyond which methods and output paths each work item uses:

| SHA-256 prefix | Change | Runs |
| --- | --- | --- |
| `6cf772f3` | First version | R100 |
| `db123656` | Adds `--methods` to run a subset of methods | Biography R500 |
| `1cdda762` | Exits without `SystemExit(0)` on success | None (a capacity-failed attempt) |
| `1e9717ff` (committed) | Adds `--parallel-gpus` and `--split-methods`, with per-item configs, records, and logs | MuSiQue, NIAH, and HotpotQA R500 |
