# L40S Latency At 16K And 32K: KV Packet Against Vanilla KV

Status: **pre-registered; runs pending.** This file fixes the design, the
estimands, and the rule that interprets them before any GPU run. Results are
added below them without changing any of them.

The [BF16 latency run](../vllm-0300-bf16-latency/) could not run 16K prompts at
concurrency 4 or 32K prompts at concurrency 2: on a 24 GB L4, their concurrent
requests need more KV cache than vLLM holds at the release benchmark's
`--gpu-memory-utilization 0.70` (54,656 tokens). This run measures those two
cells on a 48 GB L40S, with each length's lower concurrency levels as anchors on
the same hardware, and serves both methods on the same node, as the
[same-node 8K run](../vllm-0300-bf16-latency-8k-pairs/) did.

## What Runs

Everything is as in the same-node 8K run (BF16 Qwen3-4B on vLLM 0.30.0, the
release benchmark, cold `layerwise` loads with 8 readers, forced 256-token
outputs, two passes per node, one with Vanilla KV and one with KV Packet as the
cache arm, each serving its own full prefill, one warmup and 32 examples × 2
repeats interleaved across examples, each arm and level on a fresh vLLM server,
and the gate at every level), with these differences:

- **Hardware.** One AWS `g6e.8xlarge` per node: one 48 GB NVIDIA L40S, with the
  CPU count and local disk of the L4 runs' `g6.8xlarge`. Runs use the
  `aws-g6e-l40s` hardware target, which makes the release benchmark check that
  the node's GPU is an L40S, and `--gpu-memory-utilization 0.70`, as on L4.
- **Inputs.** The BF16 latency run's 16K and 32K inputs, unchanged: 32 examples
  per dataset, each exactly 16,384 logical tokens in 8 documents or 32,768 in 16.
- **Cells.** At 0.70 an L40S should hold about 160,000 tokens of vLLM KV cache
  and leave about 12 GiB outside vLLM's budget, where Cachet's provider stages
  each cache request's payload (about 2.3 GiB at 16K and 4.5 GiB at 32K):

  | Prompt | Concurrency 1 | Concurrency 2 | Concurrency 4 |
  | --- | --- | --- | --- |
  | 16K | Runs | Runs | Runs |
  | 32K | Runs | Runs | Not run: about 18 GiB of staging for four requests |

- **Nodes and order.** [`campaign-plan.json`](campaign-plan.json) lists 8 nodes,
  one per dataset at each length. At each length Vanilla runs first on two nodes
  and KV Packet on the other two, and each dataset runs in one order at 16K and
  the other at 32K.
- **Disk.** Three copies of a 32K pass's handoffs need up to 467 GB of the
  node's local disk, so two 32K passes do not fit together.
  [`same_node_runner.py`](same_node_runner.py) runs with
  `--remove-previous-local-dir`, which deletes the first pass's local working
  directory (its prepared inputs, handoffs, and vLLM environment) before the
  second pass starts. The first pass has already copied its records,
  telemetry, and logs to its output directory; handoffs are not kept. Every node
  runs with it.
- **Wheel.** Built at the commit that adds this file.

## Reported

For each cell (length and concurrency level):

- **KV Packet against Vanilla on the same node.** Median Vanilla cache-arm TTFT
  over median KV Packet cache-arm TTFT, each over the 256 requests of the
  length's 4 nodes, so values above 1 mean KV Packet is faster; and the same for
  time to completion (TTC). The 95% interval comes from 10,000 bootstrap draws,
  each resampling the length's 4 nodes with replacement and, within each drawn
  node, its 32 examples with replacement, keeping both repeats of an example and
  taking both methods' requests on the same node and examples.
- Each node's own KV Packet against Vanilla TTFT ratio.
- Each method against full prefill from its own pass, for TTFT and TTC, with
  intervals from the same draws.
- Pass order: on each node, full prefill's median TTFT in the second pass over
  the first.
- Disk and memory: each node's median cold-read time per cache load for each
  method, the tokens each load injected, and each pass's vLLM KV cache size.
- Median and 95th-percentile TTFT and TTC, and median decode tokens per second,
  per method, arm, and cell, and each node's attempts and cluster-hours.

## Interpretation Rule

On each cell's KV Packet against Vanilla TTFT ratio:

- if its interval's lower end is at least 0.97, KV Packet has no TTFT cost beyond
  3% in that cell on an L40S;
- if its interval's upper end is below 0.97, KV Packet has a TTFT cost of more
  than 3% in that cell on an L40S;
- otherwise the cell is inconclusive.

The two cells an L4 could not run, 16K at concurrency 4 and 32K at concurrency 2,
are primary; the other three are reported the same way. L40S latencies are not
compared with the L4 runs'. All results are published whatever they show.

## Rules

- A pass passes when every level's gate passes, which requires every cache request
  to attest exactly one successful cold `layerwise` load, every logical prompt to
  have the node's 16,384 or 32,768 tokens, and every response 256 tokens; a node
  passes when both of its passes do.
- The first node (`hotpotqa-32k`) is a pilot. It counts toward the run if it passes
  unchanged; if it fails, no other node is submitted until the cause is found.
- A node that loses its cluster to AWS capacity is resubmitted. A node that fails
  for any other reason is rerun once, both passes, with the same inputs; if it
  fails again, it is left out and reported.

## Budget

Runs reserve cluster-hours under the ledger workload `kv-packet-latency-l40s`,
capped at 25. In the BF16 latency run on L4, one pass took 1.3 to 1.4 hours at
16K (two levels) and 1.5 to 1.8 at 32K (one level), and in the same-node 8K run a
node's second pass saved about 0.2 hours by reusing the started cluster and the
downloaded model. An L40S prefills and decodes faster, which offsets each pass's
extra level, so a 16K node should take about 1.6 to 1.9 hours and a 32K node
about 2.0 to 2.4, and the 8 nodes about 14 to 17. If a node would exceed the cap,
the remaining nodes do not run, and this README names them.
