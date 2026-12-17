# L40S Cold-Load Probe: Loads That Share A vLLM Step

Status: **pre-registered; run pending.** This file fixes the design, the
measures, and the rule that interprets them before any GPU run. Results are
added below them without changing any of them.

In the [L40S latency run](../vllm-0300-bf16-latency-l40s/), both cache methods'
median TTFT at 16K prompts and concurrency 4 was about 2.1 times full prefill's.
That run's load telemetry locates the cost:

- Forced 256-token responses kept three of the four closed-loop clients in
  lockstep, so in every pass 48 of the 64 measured cache loads reached vLLM three
  at a time and ran as one layer-wise load job with three items.
- A three-item job took 3.08 to 3.18 s and a one-item job 0.50 to 0.59 s, so three
  loads took about 6 times as long as one. Each 1 MiB chunk read took 2.89 to
  3.00 ms in three-item jobs against 1.06 to 1.35 ms in one-item jobs, while hash
  time per chunk did not change.
- The loader's 8 reader threads and 18 pinned 16 MiB staging slots are shared by
  every load in the process (`vllm_kv_injection.cold_load.ColdLoadIO`).

Whether more readers or payloads held in host RAM would remove the slowdown
depends on its cause, which the telemetry does not show. This probe runs the
loader alone on the same hardware to find it.

## What Runs

[`cold_load_probe.py`](cold_load_probe.py) runs once as a Databricks job on one
AWS `g6e.8xlarge` (NVIDIA L40S, `aws-g6e-l40s`), with the L40S run's wheel
(commit `b6dc555a8b80052b712b2c9fde14f1f2d7b5741e`, SHA-256
`aa099527f2e0bf7ce78fb9068212ae05b5f3d2e13fd50173076ac1f7e410a51a`) installed in a
virtualenv with the serving stack's `torch==2.13.0+cu129`. It does not start vLLM.

- **Payloads.** Six random BF16 Qwen3-4B payloads of 16,320 tokens, the size of a
  16K Vanilla KV load, each with its cold-load sidecar and layer-major copy written
  by Cachet's own `build_cold_load_sidecar`, as the release benchmark writes them.
- **Loader.** `LayerwiseJob` loads one payload or three distinct payloads per job,
  at 8, 16, and 32 readers (8 is the release setting). Each layer is injected into
  a Triton-packed paged KV cache with RoPE applied to its keys, with the vLLM
  provider's own helpers, while the main thread waits on the layers in order, as
  vLLM's forward pass does.
- **Cold and warm.** Before a cold job, its files are dropped from the page cache
  and must have no resident page under `mincore`. Before a warm job, its files are
  read in full and must have every page resident, which is what payloads held in
  host RAM give the loader.
- **Order.** For each reader count, 8 repeats of four jobs: one item cold, three
  cold, one warm, three warm. Jobs rotate through the payloads.
- **Disk alone.** With plain threads and no loader, 8 or 24 threads read every
  16 MiB piece the loader would read, in its order, from one file or from three
  files interleaved, cold, 5 repeats each.
- **Layout.** The node's block devices and the local disk's mount, RAID, and LVM
  setup are recorded.

## Measures

The job time is the loader's own `job_ns`, from the job's creation until its
loader thread finishes, the field the serving telemetry recorded. For each reader
count and cache state:

- **Scaling S:** the median three-item job time over three times the median
  one-item job time. Loads that do not slow each other give S = 1; the serving
  run's 16K concurrency-4 jobs gave about 2.1.
- The median read time per 1 MiB chunk in one-item and three-item jobs.

For the disk alone, at each thread count: the median time to read three files
over three times the median time to read one.

## Interpretation Rule

On S at 8 readers, cold:

- if it is at least 1.5, the probe reproduces the serving slowdown, and then:
  - if warm S at 8 readers is below 1.2, reads from disk cause it, and payloads held
    in host RAM would remove it;
  - if cold S at 16 or 32 readers is below 1.2, more readers would remove it;
  - if the disk-alone ratio at 8 threads is at least 1.5, the disk or file system
    alone slows interleaved reads;
  - if none of these holds, the slowdown is in the loader's path past the reads,
    such as its single injection thread, and removing it needs a loader change;
- if it is below 1.2, the slowdown needs vLLM's process around the loader, such as
  the engine's other threads or GPU work, and only a serving run can test a fix;
- otherwise the probe reproduces it in part, and the same sub-rules are reported.

All results are published whatever they show. No change to Cachet's loader or
serving path follows from this probe without a separate decision.

## Rules

- The run counts if every job completes, which requires every chunk to match its
  digest, and every cold or warm job's files to be fully evicted or fully resident.
- If the run fails for a reason other than AWS capacity, it is rerun once after the
  cause is found. A run that loses its cluster to AWS capacity is resubmitted, at
  most 6 times; after that the probe stops and this README says so.

## Budget

Runs reserve cluster-hours under the ledger workload `kv-packet-cold-load-probe`,
capped at 4, with a 1.5-hour timeout per attempt. An attempt should take about
0.5 to 0.75 hours: starting the cluster, building the virtualenv, writing the
payloads, and about 10 minutes of measurement. The rest covers capacity losses and
the one rerun.

## Amendment Before The Run (2026-12-16)

The measures, conditions, and rule are unchanged. A first attempt on a new job
cluster got no AWS capacity in 30 minutes and was canceled after using 0.50
cluster-hours. The probe instead runs as a job on a single-node `g6e.8xlarge`
(one L40S) that the user started and set aside for these runs, so nothing else
uses it. That cluster runs Databricks Runtime 18.x on spot capacity with
on-demand fallback, where the L40S latency run used Runtime 15.4 ML GPU on
demand; the probe records the GPU driver and the local disk's layout, so a
difference from the latency run's nodes would show. The ledger reserves only
clusters it launches, and this cluster runs either way, so the probe's run time
is recorded instead of reserved and counts toward the 4-hour cap with the first
attempt's 0.50. The bootstrap now installs the wheel only into the probe's
virtualenv, so the cluster's own Python is not changed. The first run there
stopped in setup, before any measurement, because that runtime's Python has no
`ensurepip`; the bootstrap now builds the virtualenv with the virtualenv zipapp
that Cachet's serving environment pins, checked by its SHA-256.
