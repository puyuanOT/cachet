# Same-Node 8K Latency: KV Packet Against Vanilla KV

Status: **pre-registered; runs pending.** This file fixes the design, the
estimands, and the rule that interprets them before any GPU run. Results are
added below them without changing any of them.

In the [BF16 latency run](../vllm-0300-bf16-latency/), KV Packet's median time
to first token (TTFT) was within 3% of Vanilla KV's at 16K and 32K prompts but
6% to 21% higher at 8K. Each job ran on its own node, and the 8K gap came from
two KV Packet nodes whose cold payload reads were about a quarter slower than
the other nodes', so four nodes per method could not separate a method effect
from disk speed. This run serves both methods on the same node.

## What Runs

Everything is as in the BF16 latency run's 8K jobs (BF16 Qwen3-4B on vLLM 0.30.0,
one L4 `g6.8xlarge` per node, the release benchmark, cold `layerwise` loads with 8
readers, forced 256-token outputs, and the gate at every level), with these
differences:

- **Two passes per node.** [`same_node_runner.py`](same_node_runner.py) runs the
  release benchmark's own runner twice on one node, one pass after the other:
  once with Vanilla KV and once with KV Packet as the cache arm. Each pass
  prepares the inputs, generates its handoffs, and serves full prefill and its
  cache arm at concurrency 1, 2, and 4, each arm and level on a fresh vLLM server,
  with one warmup and 32 examples × 2 repeats interleaved across examples. Both
  passes read from the same local disk.
- **Inputs.** The BF16 latency run's 8K inputs, unchanged: 32 examples per
  dataset, each exactly 8,192 logical tokens in 4 documents.
- **Nodes and order.** [`campaign-plan.json`](campaign-plan.json) lists 8 nodes,
  two per dataset. On one node of each dataset Vanilla runs first, on the other
  KV Packet does, so pass order is balanced against method.
- **Wheel.** Built at the commit that adds this file.

## Reported

For each concurrency level:

- **KV Packet against Vanilla on the same node (primary).** Median Vanilla
  cache-arm TTFT over median KV Packet cache-arm TTFT, each over the 512 requests
  of the 8 nodes, so values above 1 mean KV Packet is faster; and the same for
  time to completion (TTC). The 95% interval comes from 10,000 bootstrap draws,
  each resampling the 8 nodes with replacement and, within each drawn node, its
  32 examples with replacement, keeping both repeats of an example and taking
  both methods' requests on the same node and examples.
- Each node's own KV Packet against Vanilla TTFT ratio.
- Each method against full prefill from its own pass, for TTFT and TTC.
- Pass order: on each node, full prefill's median TTFT in the second pass over
  the first.
- Disk: each node's median cold-read time per cache load for each method, and the
  tokens each load injected.
- Median and 95th-percentile TTFT and TTC, and median decode tokens per second,
  per method, arm, and level, and each node's attempts and cluster-hours.

## Interpretation Rule

On the primary TTFT ratio at concurrency 1:

- if its interval's lower end is at least 0.97, KV Packet has no 8K TTFT cost
  beyond 3% on the same disk, and the earlier gap is attributed to node disk speed;
- if its interval's upper end is below 0.97, KV Packet has an 8K TTFT cost of more
  than 3% on the same disk;
- otherwise the run is inconclusive.

Concurrency 2 and 4 are reported the same way. All results are published
whatever they show.

## Rules

- A pass passes when every level's gate passes, which requires every cache request
  to attest exactly one successful cold `layerwise` load, every logical prompt to
  have 8,192 tokens, and every response 256 tokens; a node passes when both of
  its passes do.
- The first node (`hotpotqa-1`) is a pilot. It counts toward the run if it passes
  unchanged; if it fails, no other node is submitted until the cause is found.
- A node that loses its cluster to AWS capacity is resubmitted. A node that fails
  for any other reason is rerun once, both passes, with the same inputs; if it
  fails again, it is left out and reported.

## Budget

Runs reserve cluster-hours under the ledger workload `kv-packet-latency-8k`,
capped at 25. From the BF16 latency run's 8K jobs, a node takes about 2.2 hours
(about 1.2 for the first pass and 1.0 for the second, which reuses the started
cluster and the downloaded model), so the 8 nodes about 17.6. If a node would
exceed the cap, the remaining nodes do not run, and this README names them.

## Amendment During The Run (2026-12-14)

The pilot node's two passes completed every level and passed every check, but
Databricks marked its task failed: `same_node_runner.py` ended with
`SystemExit(0)`, which Databricks, running the script under IPython, reports as
a failure. The release runner raises `SystemExit` only on a non-zero exit code;
the runner script now does the same, and the other seven nodes run with it. The
pilot counts toward the run, since its passes ran unchanged and passed; its
attempt is recorded as `wrapper_exit`. Before getting a node, the pilot lost four
clusters to AWS capacity, which used 1.69 cluster-hours, and the scheduler now
waits 45 minutes after a capacity loss before submitting again.
