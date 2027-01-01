# Final Rerun: The Improved Methods On The Final Comparison's Protocol

Status: **pre-registered; no job has run.** Everything up to the results is fixed here first. Results
are added below it without changing any of it.

Evidence level: **publication** (see
[`docs/evidence-policy.md`](../../../docs/evidence-policy.md)).

The [final comparison](../final-method-comparison/) measured six ways to serve document prompts. Since
then the [loader](../faster-loading/) got faster and three methods [got better](../better-quality/) on
development questions. This run measures what that is worth on the test sets, **once**, with full
prefill and Vanilla KV in the same jobs. No version here has been scored on them before.

## Arms

| Arm | What changed since the final comparison |
| --- | --- |
| Full prefill | Nothing. It shows how much two runs of the same arm differ |
| Vanilla KV | The loader only |
| KV Packet | On HotpotQA and MuSiQue, [retrained](../better-quality/) on our prompts with the 4,000 examples per dataset Attuner first used. On NIAH and Biography, still the authors' adapters |
| Attuner | Trained on 16,000 examples per dataset instead of 4,000 |
| InfoFlow KV, 15% | The loader only |
| InfoFlow KV, 25% | New: 25% of the cached tokens recomputed instead of 15%. Compared with the earlier 15% |

**The loader:** every cached payload is stored in 8 bits per value with one scale table for the model,
and its chunks are checked with BLAKE3 instead of SHA-256. CacheBlend did not change and is left out.

**NIAH and Biography run full prefill, Vanilla KV, and KV Packet only.** Their prompts have one document.
InfoFlow KV recomputes nothing there and Attuner has no adapter for them, so both would serve Vanilla
KV's bytes. They run at all because 8-bit payloads change those bytes.

**What was known about the 8-bit table.** It was calibrated before KV Packet was retrained. On 24
development documents, the retrained vectors push up to 0.07% of the header's key values past the table's
range, which raises the header's key error from 0.7% to 1.2%. The documents' own error does not change.
The table stays as approved.

## Setting

As in the [final comparison](../final-method-comparison/#setting), with the loader above and a Cachet wheel
built at the commit that adds this file: the same model, vLLM 0.30.0, 46 quality chunks on one L4 each, and
12 latency inputs on one L40S each, one job serving all its arms on one node.
[`campaign-plan.json`](campaign-plan.json) lists every job, input, adapter, and checkpoint by digest.

**Latency is measured from local disk and from host memory.** Each latency job makes both passes on its
node, and half of the jobs make the host-memory pass first. Prompts are 8K and 16K tokens at concurrency
1, 2, and 4, and 32K at 1 and 2.

## Questions And Rules

These are the final comparison's rules. [`verify_final_rerun.py`](verify_final_rerun.py) applies them with the
same functions.

1. **Is a method as good as full prefill?** *Non-inferior* on HotpotQA, MuSiQue, or NIAH if the paired 95%
   interval of its primary metric minus full prefill's has a lower end at or above −0.02. Biography is
   reported the same way as a diagnostic.
2. **Is one method better than another?** An exact two-sided sign test for every pair of cache methods on
   every dataset both run, 22 in all, Holm-adjusted. *Better* means an adjusted p-value below 0.05.
3. **Is a method faster than full prefill, and what does it cost over Vanilla KV?** Ratios of median time
   to first token (TTFT) over each length's four jobs, from disk and from host memory. *Faster* or *slower* if the
   95% interval lies wholly above or below 1. *No cost beyond 3%* over Vanilla KV if its lower end is at
   least 0.97.
4. **What did the changes do?** Each arm's primary metric minus its predecessor's in the final comparison, paired
   by example, with a 95% interval. This is descriptive, and full prefill's own difference shows the noise
   between runs. Latency is set side by side without an interval, because the two runs used different
   nodes.

Intervals use 10,000 bootstrap draws with seed 20270101. Every result is published whatever it shows.
This run changes no lifecycle field.

## Execution

- **Pilots.** `hotpotqa-00`, `niah-32k-depth-10-a`, and `latency-hotpotqa-16k` run first: the usual prompts, the
  longest ones on the smaller GPU, and the latency job with the most loads at once. They count toward the run
  if they pass unchanged. Each part's other jobs start only after its pilots pass. Until then only gates,
  load counts, and GPU-hours are read, not scores or latencies.
- **Stop.** The first job that fails for its own reasons writes a stop marker that keeps every later job of its
  part from starting. It is rerun once after the cause is understood. If it fails again, the run stops and the
  user is asked.
- **Nodes.** At most six on demand at once: four lanes of quality jobs on `g6.8xlarge` and two of latency jobs on
  `g6e.8xlarge`. A job that gets no node is retried up to three times, 15 minutes apart.
- **Budget.** 165 GPU-hours at most (workload `final-rerun`), about 110 expected: 65 for quality and 45 for
  latency. Lost attempts count. At 132 the rest is projected, and nothing runs past the cap without the
  user's agreement.
