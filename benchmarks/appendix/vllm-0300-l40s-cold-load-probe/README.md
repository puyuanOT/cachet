# L40S Cold-Load Probe: Loads That Share A vLLM Step

Status: **complete; the slowdown is partly reproduced outside vLLM, and payloads
held in host RAM remove that part.** The design, measures, and interpretation
rule below were committed in `793a25ee339f932c4f1fbe65827a32916f4020a3` before any
GPU run and amended in `293e810` and `a6996bf` (see the
[amendment](#amendment-before-the-run-2026-12-16)); the [results](#results) follow
them.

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

## Results

Interpretation, under the rule above: **the probe reproduces the serving slowdown
in part (S = 1.43 at 8 readers from disk); payloads held in host RAM remove it
(S = 0.97); more readers do not (S = 1.86 at 16 and 32 readers); and the disk alone
does not slow interleaved reads (ratio 1.08).** The run took 0.13 cluster-hours
on the dedicated cluster, and the probe used 0.64 of its 4 cluster-hours in all.

| File | Contents |
| --- | --- |
| [`cold-load-probe.json`](cold-load-probe.json) | Every timed job (wall, job, first-layer, and stall time, and each item's read and hash time, chunks, and bytes) and every disk read; the node's GPU, driver, and local-disk layout; the attempts and their cluster-hours; and the summary below. `closed_record_sha256` `6d71d17f950727d2f82036f902d6763f52ff180cd1b9af9e7a28c86fb4e9015b` |
| [`verify_cold_load_probe.py`](verify_cold_load_probe.py) | Checks the record's seal and that it holds every pre-registered condition in full, and recomputes the summary and its reading with the probe's own code |

```bash
python benchmarks/appendix/vllm-0300-l40s-cold-load-probe/verify_cold_load_probe.py
```

The loader, as medians of 8 jobs per cell:

| Readers | Payloads | One load (s) | Three loads (s) | Scaling S | Read per 1 MiB, one / three (ms) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 8 | on disk (cold) | 0.568 | 2.437 | 1.43 | 1.31 / 2.17 |
| 8 | in host RAM (warm) | 0.242 | 0.706 | 0.97 | 0.19 / 0.17 |
| 16 | on disk (cold) | 0.442 | 2.475 | 1.87 | 2.32 / 5.01 |
| 16 | in host RAM (warm) | 0.210 | 0.684 | 1.08 | 0.20 / 0.15 |
| 32 | on disk (cold) | 0.442 | 2.466 | 1.86 | 4.98 / 10.56 |
| 32 | in host RAM (warm) | 0.193 | 0.664 | 1.15 | 0.33 / 0.20 |

The disk alone, as medians of 5 cold reads per cell:

| Threads | One file (s) | Three files (s) | Ratio |
| ---: | ---: | ---: | ---: |
| 8 | 0.794 | 2.576 | 1.08 |
| 24 | 0.793 | 2.576 | 1.08 |

- Outside vLLM, one cold load took 0.57 s, as in serving (0.50 to 0.59 s), and
  three took 2.44 s, against 3.08 to 3.18 s in serving. The rest of the serving
  slowdown needs vLLM's process, which this probe cannot locate.
- From disk, a lone load read at 4.2 GB/s, faster than plain threads read the same
  pieces (3.0 GB/s), while three loads together read at 3.0 GB/s, about the rate
  plain threads sustained for three files (2.8 GB/s). Loads that coincide are held
  to the local disk's sustained rate, so S above 1 here mostly reflects how fast a
  lone load reads.
- From host RAM the loader read about 10 GB/s whether it loaded one payload or
  three: 0.24 s for one and 0.71 s for three, against 0.57 s and 2.44 s from disk.
- More readers made a lone cold load faster (0.44 s at 16 or 32 readers) but not
  three (2.47 s), and each 1 MiB read took longer as readers were added. At 8
  readers, hashing took 0.61 ms per chunk whether a job held one load or three.
- The node's local disk is ext4 on an LVM volume over a RAID0 of its two NVMe
  drives (256 KiB chunks). Its NVIDIA driver, 580.196.07, is the serving runs'.
