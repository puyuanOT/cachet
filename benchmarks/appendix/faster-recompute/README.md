# Faster Recomputation For InfoFlow KV

Status: **stopped by its rule; no code changed.** The best version profiled takes 0.354 s against 0.453 s
today and a target of 0.30 s. What is measured, the rules, and the budget were fixed before any run.
Results are added below them without changing any of them.

Evidence level: **canary** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)).

InfoFlow KV needs no training and scores about as well as Attuner, but recomputing 15% of the
cached tokens gives back most of the time that loading them saves. At 16K tokens Cachet reports
a median 0.42 s for it in the [final comparison](../final-method-comparison/). That timer does
not wait for the GPU: by time to first token the cost is 0.45 s. The authors' code took about
0.27 to 0.34 s on similar contexts and does wait. This phase measures both the same way, then
makes Cachet's faster without changing what it computes.

## Steps

1. **Profile** ([`recompute_profile.py`](recompute_profile.py), one node). Both codes run on the
   same ten HotpotQA contexts of about 16K tokens and the same GPU, and every time waits for
   the GPU at both ends. Then Cachet's time is split by stage, and measured again with each
   lead applied inside the profile alone.
2. **Leads, in the order the profile gives:** FlashInfer's attention, which takes grouped KV
   heads and one packed mask, in place of repeated heads and a dense mask per layer; reading
   from vLLM's pages only what each layer needs; and starting before the whole load has
   landed. Scoring needs layers 0 to 25, so an early start can hide at most the last 10 of 36
   layers' load.
3. **Acceptance** of the result, below.

This phase's GPU jobs wait for InfoFlow KV to pass its check against the authors' code
([`cursor/paper-parity-efc5`](https://github.com/puyuanOT/cachet/pull/589)) and for the loader
that [the loader study](https://github.com/puyuanOT/cachet/pull/590) adopts, because an early
start depends on how layers arrive.

## Rules

The faster code is accepted only if all of these hold:

- it chooses exactly the same tokens as today's code on every example compared;
- it passes the [canary's](../infoflow-kv-vllm-canary/) overwrite emulation at its registered
  limit: on the recomputed tokens, the squared error against vLLM's own values is at most 0.25
  of the squared change that recomputation makes, for keys and for values;
- it gives the same answer as that emulation on at least 36 of 40 examples. Today's code gives 37;
- its median time for selection and recomputation on the profile's contexts is 0.30 s or less.

**Stop** if the profile shows less than 20% to gain, or if 0.30 s is still missed after the leads
above. Cachet stays at the handoff boundary: no scheduler, decode loop, or block manager is
added. Every result is published whatever it shows.

## What The Profile Shows

Median seconds to choose and recompute 15% of ten 16K contexts (about 2,460 tokens each), three times
each, on one L40S. Every time waits for the GPU at both ends:

| | Whole | Against today |
| --- | ---: | ---: |
| Cachet today | 0.450 | |
| Reading a layer as one slice | 0.451 | 0% |
| FlashInfer's attention | 0.415 | 8% less |
| Both | 0.414 | 8% less |
| The authors' code | 0.342 | 24% less |

- **The two leads gain 8% together, not the 20% the stop rule asks for,** and miss 0.30 s. The third
  lead, starting before the load ends, hides load time but does not shorten this measure.
- **Attention is two thirds of the time:** 0.31 s of today's 0.45 s. Repeated KV heads and dense masks,
  which FlashInfer avoids, cost little of it. Reading vLLM's pages takes 0.014 s in all.
- **The authors do the same work in 24% less time on the same GPU,** so time is there to gain, but not
  where these leads looked.
- **Two costs were not on the list.** Both codes split the rows in two or three chunks, and each chunk
  attends to every key up to its last row; with eight chunks about a quarter of that work would go. And
  Cachet computes each layer's rotary factors again, 0.034 s in all, though they are the same for every
  layer. If attention time follows the work, both together would give about 0.32 s. That is an estimate,
  not a measurement.
- **FlashInfer's rounding moves a few choices.** On these random pages it chose 2,417 of today's 2,472
  tokens for the first context. The rule asks for exactly the same tokens, so scoring would have to stay
  on today's attention, which takes little time, with FlashInfer in the recomputation only.

[`recompute-profile.json`](recompute-profile.json) holds every timed run.

## A Second Profile (approved 2027-01-01)

By the stop rule the phase ended with the first profile. The user approved one more, of the two costs it
showed, before any of this ran. Contexts, repeats, GPU type, and measure are the same:

- **Smaller chunks.** The recomputed rows are split into 4, 8, or 16 chunks, so each attends to fewer keys
  it cannot use. Scoring stays on today's attention, so the chosen tokens cannot change.
- **Rotary factors once** for all layers of a pass.

Each fix is timed alone, the first with 8 chunks. Then come four combinations of both fixes and the slice read:
today's attention in 8 chunks, and FlashInfer's in 4, 8, and 16.

**Rule:** if the fastest of these four has a median of 0.30 s or less, it is built and must pass the
acceptance rule above. Otherwise the phase stops, and InfoFlow KV's ratio curve in the
[better-quality phase](https://github.com/puyuanOT/cachet/pull/592) runs with today's code.

### What It Shows

Median seconds over the same contexts, on one node:

| | Whole | Against today |
| --- | ---: | ---: |
| Cachet today | 0.453 | |
| Rotary factors once | 0.451 | 1% less |
| Today's attention, 8 chunks | 0.524 | 16% more |
| FlashInfer's attention, 8 chunks | 0.357 | 21% less |
| Today's attention, 8 chunks, and the rest | 0.521 | 15% more |
| FlashInfer's, 4 chunks, and the rest | 0.414 | 9% less |
| **FlashInfer's, 8 chunks, and the rest** | **0.354** | **22% less** |
| FlashInfer's, 16 chunks, and the rest | 0.373 | 18% less |
| The authors' code | 0.343 | 24% less |

- **The fastest version misses 0.30 s, so the phase stops.** It comes within 3% of the authors' code.
- **Smaller chunks help only with FlashInfer.** PyTorch's attention gets slower with more of them, and
  FlashInfer's gains turn around between 8 and 16.
- **Rotary factors were a wrong lead.** Computing them takes little; applying them takes most of that
  stage's 0.034 s.
- **What is left is mostly the model's own work.** In the fastest version attention takes about 0.22 s,
  and the MLPs, which every recomputed token needs, 0.085 s. Reading and writing vLLM's pages takes 0.015 s.
- Every version chose exactly today's tokens. FlashInfer's recomputed KV differs from today's by about 1%.

If 0.35 s is ever worth having, `flashinfer_8_all` in [`recompute_profile.py`](recompute_profile.py) is the version
to build. [`recompute-profile-second.json`](recompute-profile-second.json) holds every timed run.

The phase used 1.47 of its 20 GPU-hours.

## Run Notes

- **AWS had no node** for the first attempt of the profile's rerun. Its 0.31 GPU-hours count.

- **The profile's first job (2026-12-31) failed in Cachet's half, before any time was recorded.** The
  FlashInfer lead packed its mask and passed it as `custom_mask`, which FlashInfer packs again, so the
  GPU kernel read past the mask's end. The tests' stand-in kernel had copied the same misreading. The
  lead now uses `packed_custom_mask`, the stand-in follows FlashInfer's source and checks the mask's
  length, and the job first compares each lead's tokens and KV with today's code on the GPU. It is
  rerun once, as the rules allow. The failed attempt and its stopped retry used 0.39 GPU-hours.

## Execution

- **Nodes.** On-demand `g6e.8xlarge` (one L40S) for timing and `g6.8xlarge` (one L4) for the
  emulation, at most six nodes at once over all phases.
- **Stop marker.** A job that fails for its own reasons leaves a marker that keeps its retries
  from starting. It is rerun once after the cause is found, and a second failure stops the
  phase.
- **Budget.** The phase is capped at 20 GPU-hours (workload `faster-recompute`), counted from each
  cluster request to its end, lost attempts included. About 9 are expected. If the projection
  passes 16, the user is told, and nothing runs past the cap without the user's agreement.

[`campaign-plan.json`](campaign-plan.json) holds these settings and every input's digest.
