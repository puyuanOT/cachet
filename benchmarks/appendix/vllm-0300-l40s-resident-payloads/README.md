# L40S Serving From Host RAM: Resident Payloads At 16K

Status: **complete; Vanilla KV's TTFT from host RAM beats full prefill's at 16K
prompts and concurrency 4 on an L40S.** The design, estimands, and interpretation
rule below were committed in `66c1eb915121bacbd90048577579998efce2276c` before
any GPU run, amended once before any measurement in
`8bbd9e5d3a3729db15046b3b8fb1f4eb4013aad1`, and the [results](#results) follow
them.

In the [L40S latency run](../vllm-0300-bf16-latency-l40s/), both cache methods'
median TTFT at 16K prompts and concurrency 4 was about 2.1 times full prefill's:
forced 256-token responses kept three clients in lockstep, so most cache loads
reached vLLM three at a time and read their payloads from local disk together.
The [cold-load probe](../vllm-0300-l40s-cold-load-probe/) then ran the loader
alone on an L40S node: three 16K loads took 2.44 s from disk, held to its
sustained read rate, and 0.71 s from host RAM. This run asks whether serving the
payloads from host RAM removes the serving penalty.

## What Runs

Everything is as in the L40S latency run's 16K nodes (BF16 Qwen3-4B on vLLM
0.30.0, the release benchmark, `layerwise` loads with 8 readers, forced
256-token outputs, one warmup and 32 examples × 2 repeats interleaved across
examples at concurrency 1, 2, and 4, each arm and level on a fresh vLLM server,
and the gate at every level), with these differences:

- **Node.** All jobs run one after another on one dedicated single-node
  `g6e.8xlarge` (one L40S, `aws-g6e-l40s`) that the user set aside for these runs,
  on Databricks Runtime 18.x with spot capacity and on-demand fallback.
- **Method.** Vanilla KV only; KV Packet's TTFT was within 1.4% of Vanilla's in
  every L40S cell.
- **Two passes per job.** [`same_node_runner.py`](same_node_runner.py) runs the
  release benchmark twice on the node, each pass with its own handoffs and its
  own full prefill: once **cold**, the release default, which drops each cache
  request's payload from the page cache before sending it, and once **resident**
  (`--release-payload-residency resident`), which keeps the file each load reads
  in host RAM. A resident pass's gate requires every cache request to attest one
  full load that found all of its file's pages resident; a cold pass's gate
  requires every load to be cold, as always.
- **Jobs and order.** [`campaign-plan.json`](campaign-plan.json) lists 4 jobs, one
  per dataset, on the BF16 latency run's 16K inputs, unchanged. Two jobs run the
  cold pass first and two the resident pass first.
- **Disk.** The node keeps its local disk between jobs, so the runner deletes each
  pass's local working directory as soon as the pass succeeds
  (`--remove-local-dir-after-each-pass`).
- **Wheel.** Built at the commit that adds this file, which includes the
  resident mode.

## Reported

For each concurrency level, pooling the 256 requests per arm of the 4 jobs:

- **Full prefill against resident Vanilla KV (primary at concurrency 4).** Median
  full-prefill TTFT of the resident passes over median resident cache-arm TTFT,
  so values above 1 mean the cache arm is faster; and the same for time to
  completion (TTC).
- Full prefill against cold Vanilla KV, from the cold passes, as in the latency
  run.
- Cold against resident: median cold cache-arm TTFT over median resident cache-arm
  TTFT, and the same for TTC.
- 95% intervals from 10,000 bootstrap draws, each resampling the 4 jobs with
  replacement and, within each drawn job, its 32 examples with replacement,
  keeping both repeats of an example and both passes' requests for it.
- Each job's own ratios; full prefill's median TTFT in a job's second pass over
  its first; from telemetry, each pass's load-job times, how many loads shared a
  vLLM step, and every load's residency; median and 95th-percentile TTFT and TTC
  and median decode tokens per second per pass, arm, and level; and each job's
  attempts and run-hours.

## Interpretation Rule

On the full prefill against resident Vanilla KV TTFT ratio at concurrency 4:

- if its interval's lower end is above 1, Vanilla KV's TTFT from host RAM beats
  full prefill's at 16K prompts and concurrency 4;
- if its interval's upper end is below 1, Vanilla KV's TTFT from host RAM is still
  slower than full prefill's there;
- otherwise the run is inconclusive.

Concurrency 1 and 2 are reported the same way, and all results are published
whatever they show. Resident passes are not cold release evidence.

## Rules

- A pass passes when every level's gate passes, which requires every cache request
  to attest exactly one successful `layerwise` load in the pass's state, every
  logical prompt to have 16,384 tokens, and every response 256 tokens; a job passes
  when both of its passes do.
- The first job (`hotpotqa`) is a pilot. It counts toward the run if it passes
  unchanged; if it fails, no other job is submitted until the cause is found.
- A job that loses its node to spot reclamation is resubmitted. A job that fails
  for any other reason is rerun once, both passes, with the same inputs; if it
  fails again, it is left out and reported.

## Budget

The jobs run on the dedicated cluster, which runs either way, so the ledger,
which reserves only clusters it launches, does not reserve them; each job's run
time is recorded instead, under a soft cap of 10 run-hours. A job should take
about 1.5 to 1.7 hours, as the latency run's 16K nodes took 1.71 to 1.82 hours
including their cluster start, so the 4 jobs should take about 6 to 7 hours. If the run
would pass the cap, the remaining jobs do not run, and this README names them.

## Amendment Before Any Measurement (2026-12-17)

The design, estimands, rule, and wheel are unchanged. The pilot's first attempt
stopped in vLLM's import check, before any handoff was generated or request sent:
the process aborted with `OpenSSL internal error: FATAL FIPS SELFTEST FAILURE`.
Two diagnostic jobs on the node found the cause. Databricks Runtime 18 sets
`OPENSSL_FORCE_FIPS_MODE=0`, and the Red Hat-patched OpenSSL 1.1.1k that
opencv-python-headless bundles in the vLLM environment forces FIPS mode whenever
that variable exists, whatever its value, and then aborts on its failed self-test;
without the variable, the import check passes. The two-pass runner now starts its
passes without `OPENSSL_FORCE_FIPS_MODE` when it is `0`. The failed attempt and the
diagnostics count toward the soft cap.

## Run Notes (2026-12-17)

Nothing else changed. The pilot's second attempt passed, and the other 3 jobs
followed it on the same node in the plan's order, with no failure or spot
reclamation. Each job took 1.65 to 1.67 run-hours.

## Results

Interpretation: **Vanilla KV's TTFT from host RAM beats full prefill's at 16K
prompts and concurrency 4**: its median is 1.46 times lower (ratio 1.4619, 95% CI
[1.4457, 1.4724]), where the same node's cold passes reproduce the L40S latency
run's penalty (0.4862 [0.4797, 0.4903], against 0.4697 there). Concurrency 1 and 2
give the same interpretation. All 4 jobs passed every check at every level of
both passes, and the run used 6.77 of its 10 run-hours over 5 attempts and 3
support runs.

| File | Contents |
| --- | --- |
| [`resident-payloads.json`](resident-payloads.json) | Both arms' TTFT and TTC for every job, pass, level, example position, and repeat; each pass's checks and load telemetry (load-job times by how many loads shared the job, page residency, and vLLM KV cache size); each job's attempts and the support runs' run-hours; and every statistic below. `closed_record_sha256` `219d608d94abc3ab1330c4560f46304ccccf788d9b374cfc6a1ff21147d470a0` |
| [`verify_resident_payloads.py`](verify_resident_payloads.py) | Recomputes every percentile, decode rate, ratio, interval, per-job value, run-hour total, and each level's interpretation from the record |

```bash
python benchmarks/appendix/vllm-0300-l40s-resident-payloads/verify_resident_payloads.py
```

Ratios are reference median / treatment median, so values above 1 mean the
treatment (the cache arm against full prefill, or resident loads against cold
ones) is faster; each ratio covers 256 requests per arm over the 4 jobs:

| Comparison | Concurrency | TTFT ratio | TTFT 95% CI | TTC ratio | TTC 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full prefill vs resident Vanilla KV | 1 | 3.0512 | [3.0152, 3.0889] | 1.1823 | [1.1807, 1.1836] |
| Full prefill vs resident Vanilla KV | 2 | 2.1339 | [1.9430, 2.5463] | 1.2882 | [1.2823, 1.2914] |
| Full prefill vs resident Vanilla KV | 4 | 1.4619 | [1.4457, 1.4724] | 1.4067 | [1.4032, 1.4114] |
| Full prefill vs cold Vanilla KV | 1 | 1.7292 | [1.7120, 1.7448] | 1.1069 | [1.1054, 1.1088] |
| Full prefill vs cold Vanilla KV | 2 | 0.9726 | [0.8989, 1.1688] | 1.1283 | [1.1259, 1.1300] |
| Full prefill vs cold Vanilla KV | 4 | 0.4862 | [0.4797, 0.4903] | 1.0578 | [1.0552, 1.0628] |
| Cold vs resident Vanilla KV | 1 | 1.7591 | [1.7363, 1.7833] | 1.0672 | [1.0659, 1.0686] |
| Cold vs resident Vanilla KV | 2 | 2.1634 | [2.1495, 2.1733] | 1.1424 | [1.1417, 1.1436] |
| Cold vs resident Vanilla KV | 4 | 3.0037 | [2.9695, 3.0282] | 1.3292 | [1.3271, 1.3307] |

| Arm | Concurrency | P50 TTFT (s) | P95 TTFT (s) | P50 TTC (s, 256 tokens) | P95 TTC (s, 256 tokens) | P50 decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full prefill (cold passes) | 1 | 1.1522 | 1.1928 | 5.0484 | 5.0886 | 65.71 |
| Vanilla&nbsp;KV, cold | 1 | 0.6663 | 0.7123 | 4.5606 | 4.6064 | 65.73 |
| Full prefill (resident passes) | 1 | 1.1558 | 1.1881 | 5.0526 | 5.0835 | 65.71 |
| Vanilla&nbsp;KV, resident | 1 | 0.3788 | 0.4088 | 4.2736 | 4.3026 | 65.73 |
| Full prefill (cold passes) | 2 | 1.4388 | 1.9224 | 7.1684 | 7.2253 | 45.16 |
| Vanilla&nbsp;KV, cold | 2 | 1.4793 | 1.4917 | 6.3530 | 6.3655 | 52.52 |
| Full prefill (resident passes) | 2 | 1.4591 | 1.9284 | 7.1640 | 7.2218 | 45.10 |
| Vanilla&nbsp;KV, resident | 2 | 0.6838 | 0.7034 | 5.5612 | 5.5801 | 52.48 |
| Full prefill (cold passes) | 4 | 1.8792 | 1.9633 | 10.9862 | 11.1297 | 28.04 |
| Vanilla&nbsp;KV, cold | 4 | 3.8649 | 3.8822 | 10.3861 | 10.4028 | 39.25 |
| Full prefill (resident passes) | 4 | 1.8811 | 1.9795 | 10.9916 | 11.1649 | 28.05 |
| Vanilla&nbsp;KV, resident | 4 | 1.2867 | 1.3223 | 7.8137 | 7.8465 | 39.23 |

| Job | Pass order | Full prefill vs resident Vanilla KV TTFT, c1/2/4 | Full prefill vs cold Vanilla KV TTFT, c1/2/4 | Median load job, cold / resident (ms): one load at c1; three loads at c4 |
| --- | --- | ---: | ---: | ---: |
| `hotpotqa` | cold then resident | 3.058 / 2.137 / 1.466 | 1.754 / 0.984 / 0.484 | 578.7 / 255.7; 3075.5 / 705.3 |
| `musique` | resident then cold | 3.082 / 2.132 / 1.465 | 1.733 / 0.969 / 0.481 | 576.5 / 258.1; 3059.9 / 704.7 |
| `niah` | cold then resident | 3.000 / 2.128 / 1.451 | 1.709 / 1.036 / 0.490 | 584.9 / 259.7; 3073.2 / 705.2 |
| `biography` | resident then cold | 3.085 / 2.116 / 1.453 | 1.728 / 0.981 / 0.488 | 587.9 / 256.6; 3063.0 / 724.2 |

- From host RAM, Vanilla KV's median TTFT is 3.05 times lower than full prefill's
  at concurrency 1, 2.13 times at 2, and 1.46 times at 4, and every job's ratio is
  within 2% of the pooled one at each level, whichever pass ran first. From local
  disk on the same node it is 1.73 times lower at concurrency 1, matches full
  prefill's at 2 (the interval includes 1), and is 2.06 times higher at 4, the
  L40S latency run's pattern (ratios 1.89, 0.97, and 0.47 there).
- Loads still reach vLLM together at concurrency 4: in both passes of every job,
  48 of the 64 measured loads shared their vLLM step with two others. From host
  RAM those three-load jobs took 0.70 to 0.72 s, against 3.06 to 3.08 s from disk,
  and a lone load at concurrency 1 took 0.26 s against 0.58 to 0.59 s, in line
  with the cold-load probe's 0.71 s for three loads from host RAM.
- Resident loads cut the cache arm's TTFT 1.76 times against cold ones at
  concurrency 1, 2.16 times at 2, and 3.00 times at 4, and its time to completion
  1.07 to 1.33 times, as its decode rate does not change (39.2 tokens per second
  at concurrency 4 in both passes, against 28.0 for full prefill). From host RAM
  it finishes 256-token responses 1.18 to 1.41 times sooner than full prefill,
  against 1.06 to 1.13 times from disk.
- Every load of a resident pass found all of its file's pages resident, and every
  load of a cold pass none. Full prefill's median TTFT in a job's second pass was
  within 5% of its first at every level (0.952 to 1.012), and the cache arms' vLLM
  servers held 167,952 tokens of KV cache.
- A resident pass keeps every payload it serves in host RAM: 32 payloads of about
  2.4 GB at 16K. That models a deployment whose hot documents fit in host RAM; a
  load whose payload is not resident still reads from disk, as in the cold passes,
  and resident passes are not cold release evidence.
