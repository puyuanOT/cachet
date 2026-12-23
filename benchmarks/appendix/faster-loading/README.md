# Faster Loading Of Stored KV Payloads

Status: **pre-registered; runs pending.** This file fixes what is measured, the rules, and
the budget before any run. Results are added below them without changing any of them.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)).

Every cache method Cachet serves waits for the same thing: its stored KV to reach the GPU. At
16K tokens with one request at a time, the load is 0.58 s of Vanilla KV's 0.66 s time to first
token (TTFT) in the [final comparison](../final-method-comparison/). This phase finds where
that time goes and changes the loader where a change pays. KV Packet, Attuner, and InfoFlow KV
use the same loader, so they gain from the same changes.

## What Existing Records Already Show

At 16K tokens on an L40S, from the final comparison's load telemetry, the
[resident-payload run](../vllm-0300-l40s-resident-payloads/), and the
[cold-load probe](../vllm-0300-l40s-cold-load-probe/):

| Payloads | Loads at once | Load time (s) | Read rate, all loads together | Hashing, share of reader time |
| --- | ---: | ---: | ---: | ---: |
| On local disk | 1 | 0.58 | 4.2 GB/s | 32% |
| On local disk | 3 | 3.08 | 2.4 GB/s | 17% |
| In host memory | 1 | 0.26 | about 10 GB/s | about 76% |
| In host memory | 3 | 0.71 | about 10 GB/s | about 76% |

Each load is 2.4 GB. So the leads differ by where the payloads are. From disk, reading is
most of the time, and three loads at once are held to what the disk sustains, so fewer bytes
should help and cheaper checksums should help little. From host memory, hashing is most of
the time. The profile tests both.

## Steps

1. **Profile** ([`loader_profile.py`](loader_profile.py), one node). It times the loader alone
   on the probe's payloads, replacing one thing at a time: SHA-256 by BLAKE3, SHA-256 by
   nothing (the least any checksum can cost), and bf16 payloads by int8 ones that the GPU
   decodes. It also times the same bytes copied from pinned memory, injection alone, the
   check that attests a cold read, and Cachet's payload generator on 40 real examples.
2. **Host memory for every method.** Vanilla KV, KV Packet, Attuner, and InfoFlow KV at 16K and
   concurrency 1, 2, and 4 with payloads in host memory, on the final comparison's four 16K
   inputs. Only Vanilla KV has been measured this way.
3. **Changes, one at a time, in this order:** BLAKE3 instead of SHA-256 for chunk digests; int8
   payloads, scaled per head and channel and decoded on the GPU; a cache in pinned host
   memory whose entries are verified when they enter; the cold-read check moved off the
   request path; then anything else the profile shows. A change is built only if the profile
   says it could pass the rule below. Each is measured against the loader with every change
   adopted before it.

The profile's own numbers decide what is built. They are not evidence that a change helps
serving; only step 3 is.

## Rules

**A change is adopted** if, serving Vanilla KV at 16K with the old and the new loader in the same
jobs, median TTFT is at least 10% faster at concurrency 1 or 4, with the 95% interval of the
ratio above 1, and no cell is more than 3% slower. Cells are concurrency 1, 2, and 4, from
disk and from host memory where the change applies to both.

**A change that keeps the stored values** (all but int8) must also put exactly the same bytes in
GPU memory as today's loader, and reject a payload with any flipped byte.

**int8 changes the values, so it must also keep quality.** Every method serves bf16 and int8
payloads on 2,000 development examples (1,000 HotpotQA and 1,000 MuSiQue questions from the
training splits, used to train none of our adapters) and 300 newly built NIAH prompts
([`development_inputs.py`](development_inputs.py)). It is dropped if any method's primary metric
drops by more than 0.02 on either set, judged by the lower end of the paired 95% interval. The
development examples share no id or question with Quality v2's test sets. int8 payloads get
their own artifact identity.

Intervals are 95% percentile intervals from 10,000 paired bootstrap resamples with seed
20261224. Latency intervals resample jobs, then examples within each job. Every result is
published whatever it shows.

## Run Notes

- **The profile's first job (2026-12-23) failed in set-up, before any timing.** It passed the
  handoff command a generator version of its own, and Cachet refuses to write artifacts whose
  stated version is not the generator's. The script now passes the real version, and was run
  end to end on a CPU with a tiny model before the one rerun the rules allow. That attempt and
  two automatic retries, which the stop marker ended, used 0.41 GPU-hours.

## Execution

- **Nodes.** On-demand `g6e.8xlarge` (one L40S) for timing and `g6.8xlarge` (one L4) for quality,
  at most six nodes at once over all phases. A job that gets no node is retried up to three
  times, 15 minutes apart.
- **Stop.** A job that fails for its own reasons leaves a marker that keeps its retries from
  starting. It is rerun once after the cause is found, and a second failure stops the phase.
- **Budget.** The phase is capped at 45 GPU-hours (workload `faster-loading`), counted from each
  cluster request to its end, lost attempts included. About 26 are expected: 2 for the profile,
  8 for host memory, 10 for the changes, and 6 for int8's quality. If the projection passes 36,
  the user is told, and nothing runs past the cap without the user's agreement.

[`campaign-plan.json`](campaign-plan.json) holds these settings and every input's digest.
