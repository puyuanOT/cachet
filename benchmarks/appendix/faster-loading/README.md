# Faster Loading Of Stored KV Payloads

Status: **complete; BLAKE3 chunk digests and 8-bit payloads pass their rules.** What is measured, the
rules, and the budget were fixed before any run. Results are added below them without changing any
of them.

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

## What The Profile Shows

Median time of one 16K load job (2.4 GB of bf16 KV) and of three at once, in seconds, on an
L40S with 8 readers. The loader ran alone, without vLLM:

| Payload | Chunk check | Disk, 1 load | Disk, 3 loads | Host memory, 1 load | Host memory, 3 loads |
| --- | --- | ---: | ---: | ---: | ---: |
| bf16 | SHA-256 (today) | 0.51 | 2.45 | 0.24 | 0.70 |
| bf16 | BLAKE3 | 0.43 | 2.48 | 0.22 | 0.69 |
| bf16 | none | 0.38 | 2.49 | 0.21 | 0.68 |
| int8 | SHA-256 | 0.27 | 0.71 | 0.14 | 0.45 |
| int8 | BLAKE3 | 0.22 | 0.58 | 0.13 | 0.44 |

- **From host memory the limit is the copy to the GPU, not hashing.** Hashing is most of the
  reader threads' time there, as the records above suggested, but the readers wait for the
  copy: about 13.5 GB/s, whatever the bytes come from. Dropping the checksum altogether would
  save 10%.
- **BLAKE3 pays for one load at a time from disk** (17% less load time) and hardly anywhere
  else. It is worth building, because that is the common cold case.
- **int8 pays everywhere,** since every path is limited by bytes. Three int8 loads from disk
  took less than a third of the bf16 time, more than half the bytes explain: 3.6 GB read at
  5 to 6 GB/s, 7.2 GB at 2.9. Short bursts seem to run above the disk's sustained rate, so
  only the serving runs can show how much of this holds.
- **A pinned-memory cache is not built.** Copying the same bytes from pinned memory, with no
  file read and no hash, took 0.23 s for one load and 0.70 s for three, the same as today's
  loader from host memory.
- **The check that attests a cold read takes 26 ms from disk and 50 ms from host memory** on
  every measured load. Only benchmark runs do it.
- **The payload generator spends more than half of its time on SHA-256.** It took 196 s for
  40 examples (15.8 GB), of which 108 s hashed the same bytes about 12 times over; the model
  itself took 19 s. It now hashes each payload object once, generates the next chunk while the
  last is written, and writes handoffs on four threads. Its files are identical byte for byte.

[`loader-profile.json`](loader-profile.json) holds every timed job.

## What The Loader Comparison Shows

Vanilla KV's median TTFT at 16K tokens, in seconds, over the HotpotQA and MuSiQue inputs. Each column
adds one change to the one before it, on the same nodes. All 16 benchmark passes met the release
benchmark's own checks:

| Payloads | Concurrency | Today | + BLAKE3 | + int8 | + faster cold-read check | Full prefill |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Local disk | 1 | 0.60 | 0.51 | 0.30 | 0.29 | 1.13 |
| Local disk | 2 | 1.48 | 1.47 | 0.55 | 0.53 | 1.47 |
| Local disk | 4 | 3.86 | 3.85 | 1.46 | 1.45 | 1.87 |
| Host memory | 1 | 0.38 | 0.36 | 0.27 | 0.25 | 1.14 |
| Host memory | 2 | 0.69 | 0.64 | 0.45 | 0.43 | 1.43 |
| Host memory | 4 | 1.31 | 1.26 | 0.90 | 0.82 | 1.86 |

- **BLAKE3 is adopted.** It is 1.17× [1.16, 1.18] faster for one request at a time from disk, and
  slower nowhere. In every other cell it gains less than 9%.
- **int8 is fast enough,** and it keeps quality (below), so it is adopted too. On top of BLAKE3 it is 1.73× to 2.68×
  faster from disk and 1.31× to 1.43× from host memory. At concurrency 4 from disk, bf16 payloads
  make Vanilla KV half as fast as full prefill. With int8 it is 1.28× faster than full prefill.
- **The faster cold-read check is not adopted.** Its best cell gains 9.6%, under the rule's 10%, so the
  code is back to the check it had. It only ever ran in benchmarks.

Both jobs ran the same four loaders, so each interval resamples two jobs. It covers differences
between these two nodes and inputs, not between nodes in general.

## What Host Memory Does For Every Method

Median TTFT at 16K tokens in seconds, with payloads already in host memory and today's loader, over all
four 16K inputs. Below each time is how many times faster it is than full prefill, with its 95%
interval. All 48 benchmark cells met the release benchmark's own checks:

| Concurrency | Full prefill | Vanilla KV | KV Packet | Attuner | InfoFlow KV |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.14 | 0.38 | 0.38 | 0.37 | 0.82 |
| | | 2.99 [2.94, 3.07] | 2.97 [2.88, 3.02] | 3.09 [3.04, 3.12] | 1.39 [1.37, 1.40] |
| 2 | 1.45 | 0.69 | 0.70 | 0.69 | 1.59 |
| | | 2.11 [1.90, 2.44] | 2.08 [1.88, 2.41] | 2.09 [1.89, 2.42] | 0.91 [0.82, 1.05] |
| 4 | 1.82 | 1.30 | 1.31 | 1.30 | 3.06 |
| | | 1.41 [1.38, 1.44] | 1.40 [1.38, 1.42] | 1.40 [1.37, 1.44] | 0.60 [0.59, 0.60] |

- **Vanilla KV, KV Packet, and Attuner are faster than full prefill at every concurrency.** From disk, in
  the final comparison, they were about even with it at concurrency 2 and half as fast at 4. The
  three stay within 5% of each other.
- **InfoFlow KV gains too, but recomputation now dominates.** It takes 0.44 s more than Vanilla KV for
  one request, and the cost grows with concurrency: at 4 it is still slower than full prefill. Faster
  loading cannot fix that; the faster-recompute phase has to.

## What 8-Bit Payloads Do To Quality

Every method served each example from bf16 and from int8 payloads. The score is Quality v2's primary
metric, and the difference is int8 minus bf16, with its 95% interval. The rule allows a lower end of
−0.02:

| Method | HotpotQA, bf16 / int8 | MuSiQue, bf16 / int8 | Difference, 2,000 examples | NIAH, bf16 / int8 | Difference, 300 prompts |
| --- | ---: | ---: | ---: | ---: | ---: |
| Vanilla KV | 0.250 / 0.246 | 0.024 / 0.022 | −0.0030 [−0.0075, +0.0015] | 0.993 / 0.990 | −0.0033 [−0.0100, +0.0000] |
| KV Packet | 0.425 / 0.429 | 0.106 / 0.104 | +0.0010 [−0.0040, +0.0060] | 1.000 / 1.000 | +0.0000 [+0.0000, +0.0000] |
| Attuner | 0.520 / 0.514 | 0.116 / 0.117 | −0.0025 [−0.0060, +0.0010] | | |
| InfoFlow KV | 0.506 / 0.510 | 0.115 / 0.117 | +0.0030 [−0.0025, +0.0085] | | |

- **int8 is adopted.** On either set, no method drops by more than 0.0034, and no interval reaches
  below −0.0100. Single datasets move a little more: Attuner loses 0.006 on HotpotQA.
- **Scores hold, but wording often changes.** On HotpotQA 83% to 96% of the answers are the same text from
  both, and on MuSiQue 79% to 92%, except Vanilla KV's, where only 36% are. No run repeated bf16 against
  itself, so how much of that is int8 and how much is ordinary rounding is not known.
- **What this does not cover:** Biography, any model but Qwen3-4B-Instruct-2507, and Quality v2's own test
  sets, which the final run will use. The scores here are not comparable with the final comparison's,
  because these are training-split questions.

Every request in these runs loaded its whole payload, and every InfoFlow KV request recomputed its tokens.

## What Became The Default

Decided on 2026-12-30, after these results:

- **BLAKE3 is the default** for new vLLM handoffs with payload chunk checksums. SHA-256 payloads load
  as before, and `--payload-chunk-digest sha256` still makes them.
- **bf16 stays the default.** int8 is opt-in, because each model needs its own calibrated scale table and
  SGLang cannot read it. The recomputation, quality, and final-run phases that follow use it.

## Evidence

[`faster-loading.json`](faster-loading.json) holds every request's timings and every example's scores.
[`verify_faster_loading.py`](verify_faster_loading.py) recomputes each ratio, interval, and decision from
them; it was committed before any int8 score was read. The phase used 39.42 of its 45 GPU-hours, 14 of
them on four jobs that failed, two of which had finished three runs each that are used here.

## Amendments Before Any Serving Run (2026-12-23)

The rules are unchanged. The profile and the code settled what steps 2 and 3 run:

- **A pinned-memory cache is not built,** since the profile shows nothing to gain.
- **int8 uses one scale table for the model,** not one per payload: one scale per layer, key or
  value, head, and channel. A document's stored bytes then do not depend on its neighbours.
  The table covers Vanilla KV's and KV Packet's payloads and is calibrated on training-split
  documents outside the development set ([`int8_job.py`](int8_job.py)): 276 payloads, 1.4
  million tokens. On 30 held-out documents its error is 0.8% of the keys and 1.4% of the values,
  against 0.5% and 0.7% with a table per document. Its digest was added to the plan before any
  quality run.
- **int8's quality check** ([`int8_quality.py`](int8_quality.py)) runs on `g6e.8xlarge` too,
  because one process holds both the generator's and vLLM's copy of the model. On the
  one-document NIAH prompts it serves Vanilla KV and KV Packet: InfoFlow KV recomputes nothing
  there and Attuner has no adapter for them, so both serve Vanilla KV's bytes.
- **Two jobs compare the loaders,** on the HotpotQA and MuSiQue 16K inputs. Each runs the
  release benchmark four times from disk and four times from host memory on one node: today's
  loader, then with BLAKE3, then with BLAKE3 and int8, then also with the faster cold-read
  check. The second job runs them in the opposite order. A change is compared with the last
  adopted loader before it.
- **The faster payload generator** serves every run of this phase. It writes the same bytes.

## Run Notes

- **The profile's first job (2026-12-23) failed in set-up, before any timing.** It passed the
  handoff command a generator version of its own, and Cachet refuses to write artifacts whose
  stated version is not the generator's. The script now passes the real version, and was run
  end to end on a CPU with a tiny model before the one rerun the rules allow. That attempt and
  two automatic retries, which the stop marker ended, used 0.41 GPU-hours.

- **The first int8 quality job (2026-12-23) failed on its first request, before any score.** The
  harness passed on the handoffs' default prompt mode, which Cachet's vLLM provider refuses. Its
  CPU check had replaced the provider. Every kind of run in the job has now been checked on a
  CPU with the real provider, model, and adapters. The job is rerun once, as the rules allow.
  The failed attempt and its stopped retry used 0.26 GPU-hours.
- **The rerun (2026-12-24) finished three of its four runs and failed on the fourth, so by the rule
  above the phase stopped for the user's decision.** On NIAH's 32K-token prompts the GPU ran out
  of memory: vLLM's share, the generator preparing the next batch, and a 4.5 GB payload staged
  for its load no longer fit together. Its HotpotQA runs (Vanilla KV and InfoFlow KV, and
  Attuner) and its MuSiQue run (KV Packet) are complete. No quality difference had been read.
  Jobs already running were left to finish, and nothing new was started. The second quality job
  then finished its MuSiQue runs (Vanilla KV and InfoFlow KV, and Attuner) and its HotpotQA run
  (KV Packet), and ran out of memory on its NIAH run in the same way.
- **On 2026-12-30 the user approved one more rerun of the two NIAH runs,** still before any quality
  difference had been read. vLLM gets 0.38 of the GPU instead of 0.5, a batch is prepared only
  after the one before it is served, and each job serves its two longest prompts first.
- **What int8 adds to a prompt's KV is less than bf16's own rounding.** In that check, quantizing
  a prompt's KV changed its keys by 0.5% and its values by 1.8%, while running the same bf16
  forward pass twice on the CPU changed them by 1.9% and 6.0%.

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
