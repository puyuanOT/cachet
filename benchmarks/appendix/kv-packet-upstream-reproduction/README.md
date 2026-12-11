# KV Packet Upstream Reproduction (Qwen3-4B)

Status: **pre-registered; runs pending.** This file fixes the protocol and the
pass criteria before any GPU run. Results are added below them without changing
the criteria.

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
