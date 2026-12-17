# L40S Serving From Host RAM: Resident Payloads At 16K

Status: **pre-registered; runs pending.** This file fixes the design, the
estimands, and the rule that interprets them before any GPU run. Results are
added below them without changing any of them.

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
including their cluster start, so the 4 jobs about 6 to 7 hours. If the run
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
