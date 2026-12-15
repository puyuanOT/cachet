# Same-Node 8K Latency: KV Packet Against Vanilla KV

Status: **complete; KV Packet has no 8K TTFT cost beyond 3% on the same disk.**
The design, estimands, and interpretation rule below were committed in
`4c527e9754deb7783603c0ee2e9d59d07e3fa837` before any GPU run and amended once,
in `b51930c`; the [results](#results) follow them.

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

## Results

Interpretation: **KV Packet has no 8K TTFT cost beyond 3% on the same disk** at
concurrency 1, 2, and 4, so the BF16 latency run's 8K gap is attributed to node
disk speed. All 8 nodes passed every check at every level of both passes. The
run used 20.73 of its 25 cluster-hours over 13 attempts, five of which lost their
cluster to AWS capacity.

| File | Contents |
| --- | --- |
| [`bf16-latency-8k-pairs.json`](bf16-latency-8k-pairs.json) | Both arms' TTFT and TTC for every node, pass, level, example position, and repeat; each pass's checks, injected tokens, cold-read time, and vLLM KV cache size; each node's attempts and cluster-hours; and every statistic below. `closed_record_sha256` `fe3b7bbbf6acbfe2452fd48c3e93e61043a933640a4edfd39e83f44f0ec3e711` |
| [`verify_bf16_latency_8k_pairs.py`](verify_bf16_latency_8k_pairs.py) | Recomputes every percentile, decode rate, ratio, interval, node total, and the interpretation from the record |

```bash
python benchmarks/appendix/vllm-0300-bf16-latency-8k-pairs/verify_bf16_latency_8k_pairs.py
```

Ratios are reference median / treatment median, so values below 1 mean KV
Packet is slower; each pooled ratio covers 512 requests per arm over the 8 nodes:

| Comparison | Concurrency | TTFT ratio | TTFT 95% CI | TTC ratio | TTC 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| KV Packet vs Vanilla KV, same node | 1 | 0.9883 | [0.9820, 0.9943] | 0.9994 | [0.9983, 1.0019] |
| KV Packet vs Vanilla KV, same node | 2 | 0.9857 | [0.9812, 0.9917] | 0.9981 | [0.9974, 0.9998] |
| KV Packet vs Vanilla KV, same node | 4 | 0.9859 | [0.9849, 0.9889] | 0.9950 | [0.9944, 0.9975] |
| Vanilla KV vs full prefill | 1 | 4.4785 | [4.3844, 4.5807] | 1.1207 | [1.1170, 1.1241] |
| Vanilla KV vs full prefill | 2 | 2.9796 | [2.7212, 3.2494] | 1.2188 | [1.2105, 1.2248] |
| Vanilla KV vs full prefill | 4 | 1.8900 | [1.8420, 1.9193] | 1.3299 | [1.3115, 1.3405] |
| KV Packet vs full prefill | 1 | 4.3979 | [4.3127, 4.5025] | 1.1184 | [1.1150, 1.1224] |
| KV Packet vs full prefill | 2 | 2.9459 | [2.6901, 3.2114] | 1.2170 | [1.2099, 1.2225] |
| KV Packet vs full prefill | 4 | 1.8790 | [1.8293, 1.9128] | 1.3287 | [1.3159, 1.3354] |

| Arm | Concurrency | P50 TTFT (s) | P95 TTFT (s) | P50 TTC (s, 256 tokens) | P95 TTC (s, 256 tokens) | P50 decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full prefill (Vanilla passes) | 1 | 1.5917 | 1.6754 | 11.2089 | 11.3360 | 26.63 |
| Vanilla&nbsp;KV | 1 | 0.3554 | 0.3697 | 10.0015 | 10.0266 | 26.54 |
| Full prefill (KV Packet passes) | 1 | 1.5815 | 1.6740 | 11.1914 | 11.3327 | 26.65 |
| KV&nbsp;Packet | 1 | 0.3596 | 0.3740 | 10.0070 | 10.0418 | 26.53 |
| Full prefill (Vanilla passes) | 2 | 1.9674 | 2.2902 | 14.2358 | 14.3901 | 20.95 |
| Vanilla&nbsp;KV | 2 | 0.6603 | 0.6915 | 11.6798 | 11.7140 | 23.25 |
| Full prefill (KV Packet passes) | 2 | 1.9733 | 2.2953 | 14.2413 | 14.3936 | 20.95 |
| KV&nbsp;Packet | 2 | 0.6698 | 0.6972 | 11.7022 | 11.7363 | 23.22 |
| Full prefill (Vanilla passes) | 4 | 2.6540 | 3.1626 | 19.8784 | 20.3208 | 14.88 |
| Vanilla&nbsp;KV | 4 | 1.4042 | 1.4477 | 14.9469 | 15.0001 | 18.91 |
| Full prefill (KV Packet passes) | 4 | 2.6763 | 3.1358 | 19.9608 | 20.2564 | 14.83 |
| KV&nbsp;Packet | 4 | 1.4244 | 1.4666 | 15.0227 | 15.0525 | 18.85 |

| Node | Pass order | KV Packet vs Vanilla TTFT, c1 / c2 / c4 | Median cold read per load, c1, Vanilla / KV Packet (ms) |
| --- | --- | ---: | ---: |
| `hotpotqa-1` | Vanilla then KV Packet | 0.982 / 0.980 / 0.986 | 292.6 / 297.9 |
| `hotpotqa-2` | KV Packet then Vanilla | 0.991 / 0.990 / 0.985 | 300.7 / 302.4 |
| `musique-1` | Vanilla then KV Packet | 0.975 / 0.980 / 0.985 | 290.5 / 296.6 |
| `musique-2` | KV Packet then Vanilla | 1.004 / 0.995 / 0.985 | 302.7 / 301.2 |
| `niah-1` | Vanilla then KV Packet | 0.989 / 0.980 / 0.986 | 292.0 / 294.8 |
| `niah-2` | KV Packet then Vanilla | 0.993 / 0.987 / 0.988 | 304.3 / 307.1 |
| `biography-1` | Vanilla then KV Packet | 0.992 / 0.991 / 0.986 | 304.1 / 305.9 |
| `biography-2` | KV Packet then Vanilla | 0.984 / 0.982 / 0.986 | 302.5 / 306.7 |

- On the same node, KV Packet's median TTFT is 1.2% to 1.4% above Vanilla's at
  every level, and every node's ratio at concurrency 1 lies between 0.975 and
  1.004 whichever method ran first. KV Packet's handoffs hold 64 more slots per
  example (16 per document) and are loaded whole, and on the same disk its cold
  reads took from 0.5% less to 2.1% more time than Vanilla's.
- Every node read an 8K payload in 290 to 307 ms, and none of the slow-reading
  nodes the BF16 latency run met (about 380 ms) appeared. On the same nodes, KV
  Packet's TTFT is 4.40 times lower than full prefill's at concurrency 1, against
  3.68 times across that run's separate nodes.
- TTC differs from Vanilla's by at most 0.5%, and full prefill's median TTFT in a
  node's second pass was within 2% of its first on every node at concurrency 1.
