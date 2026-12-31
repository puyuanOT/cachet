# Faster Recomputation For InfoFlow KV

Status: **pre-registered; runs pending.** This file fixes what is measured, the rules, and
the budget before any run. Results are added below them without changing any of them.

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

## Run Notes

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
