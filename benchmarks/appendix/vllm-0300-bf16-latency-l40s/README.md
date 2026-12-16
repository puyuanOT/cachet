# L40S Latency At 16K And 32K: KV Packet Against Vanilla KV

Status: **complete; KV Packet has no TTFT cost beyond 3% against Vanilla KV in
any cell on an L40S.** The design, estimands, and interpretation rule below were
committed in `b6dc555a8b80052b712b2c9fde14f1f2d7b5741e` before any GPU run, and
the [results](#results) follow them. Rebasing the pull request branch onto main
later gave that commit a new hash with the same files; the original is kept on
the branch `cursor/kv-packet-latency-l40s-provenance-efc5`.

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

## Run Notes (2026-12-15 and 16)

Nothing in the design changed. AWS had no `g6e.8xlarge` capacity for the pilot's
first seven attempts, which used 2.86 cluster-hours, and the pilot got a node on
its eighth, the last attempt a retry cap agreed during the run allowed. After the
pilot, at most one cluster waited for capacity at a time, and the 16K nodes'
Databricks timeout, which sets their ledger reservation, was lowered from 4 to 3
hours so they could start while the 32K nodes ran. No other cluster was lost.

## Results

Interpretation: **KV Packet has no TTFT cost beyond 3% against Vanilla KV in any
cell on an L40S**, including the primary cells, 16K at concurrency 4 and 32K at
concurrency 2. All 8 nodes passed every check at every level of both passes. The
run used 20.17 of its 25 cluster-hours over 15 attempts, seven of which lost
their cluster to AWS capacity before the pilot got a node.

| File | Contents |
| --- | --- |
| [`bf16-latency-l40s.json`](bf16-latency-l40s.json) | Both arms' TTFT and TTC for every node, pass, level, example position, and repeat; each pass's checks, injected tokens, cold-read time, and vLLM KV cache size; each node's attempts and cluster-hours; and every statistic below. `closed_record_sha256` `0b26dd1c9eedde3251240a230132ee8823aa4a294fc49ffd9597951b1fd951b8` |
| [`verify_bf16_latency_l40s.py`](verify_bf16_latency_l40s.py) | Recomputes every percentile, decode rate, ratio, interval, node total, and each cell's interpretation from the record |

```bash
python benchmarks/appendix/vllm-0300-bf16-latency-l40s/verify_bf16_latency_l40s.py
```

Ratios are reference median / treatment median, so values below 1 mean the
treatment (KV Packet, or the cache method against full prefill) is slower; each
ratio covers 256 requests per arm over the length's 4 nodes:

| Comparison | Prompt | Concurrency | TTFT ratio | TTFT 95% CI | TTC ratio | TTC 95% CI |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| KV Packet vs Vanilla KV, same node | 16K | 1 | 1.0022 | [0.9875, 1.0088] | 0.9988 | [0.9967, 0.9996] |
| KV Packet vs Vanilla KV, same node | 16K | 2 | 0.9860 | [0.9847, 0.9875] | 0.9945 | [0.9942, 0.9949] |
| KV Packet vs Vanilla KV, same node | 16K | 4 | 0.9900 | [0.9893, 0.9908] | 0.9939 | [0.9935, 0.9940] |
| KV Packet vs Vanilla KV, same node | 32K | 1 | 0.9859 | [0.9837, 0.9882] | 0.9943 | [0.9937, 0.9948] |
| KV Packet vs Vanilla KV, same node | 32K | 2 | 0.9903 | [0.9886, 0.9919] | 0.9933 | [0.9928, 0.9938] |
| Vanilla KV vs full prefill | 16K | 1 | 1.8896 | [1.7597, 1.9364] | 1.1182 | [1.1092, 1.1236] |
| Vanilla KV vs full prefill | 16K | 2 | 0.9706 | [0.8687, 1.1221] | 1.1142 | [1.1061, 1.1290] |
| Vanilla KV vs full prefill | 16K | 4 | 0.4697 | [0.4524, 0.4926] | 1.0543 | [1.0247, 1.0651] |
| Vanilla KV vs full prefill | 32K | 1 | 2.0202 | [1.9828, 2.0966] | 1.2491 | [1.2399, 1.2684] |
| Vanilla KV vs full prefill | 32K | 2 | 0.9853 | [0.8876, 1.1258] | 1.2259 | [1.2066, 1.2468] |
| KV Packet vs full prefill | 16K | 1 | 1.8690 | [1.7016, 1.8958] | 1.1136 | [1.1012, 1.1166] |
| KV Packet vs full prefill | 16K | 2 | 0.9470 | [0.8790, 1.1262] | 1.1123 | [1.1029, 1.1266] |
| KV Packet vs full prefill | 16K | 4 | 0.4708 | [0.4631, 0.4856] | 1.0441 | [1.0311, 1.0551] |
| KV Packet vs full prefill | 32K | 1 | 1.9806 | [1.9387, 2.0332] | 1.2394 | [1.2286, 1.2527] |
| KV Packet vs full prefill | 32K | 2 | 0.9655 | [0.8750, 1.1049] | 1.2121 | [1.1940, 1.2220] |

| Arm | Prompt | Concurrency | P50 TTFT (s) | P95 TTFT (s) | P50 TTC (s, 256 tokens) | P95 TTC (s, 256 tokens) | P50 decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full prefill (Vanilla passes) | 16K | 1 | 1.1300 | 1.2288 | 5.0420 | 5.1402 | 65.44 |
| Vanilla&nbsp;KV | 16K | 1 | 0.5980 | 0.6814 | 4.5090 | 4.5923 | 65.46 |
| Full prefill (KV Packet passes) | 16K | 1 | 1.1153 | 1.1762 | 5.0274 | 5.0895 | 65.44 |
| KV&nbsp;Packet | 16K | 1 | 0.5967 | 0.6827 | 4.5146 | 4.6001 | 65.35 |
| Full prefill (Vanilla passes) | 16K | 2 | 1.4318 | 1.9386 | 7.0914 | 7.3009 | 45.26 |
| Vanilla&nbsp;KV | 16K | 2 | 1.4750 | 1.4862 | 6.3644 | 6.3744 | 52.36 |
| Full prefill (KV Packet passes) | 16K | 2 | 1.4166 | 1.9508 | 7.1181 | 7.2696 | 45.23 |
| KV&nbsp;Packet | 16K | 2 | 1.4959 | 1.5082 | 6.3994 | 6.4107 | 52.22 |
| Full prefill (Vanilla passes) | 16K | 4 | 1.8118 | 2.0741 | 10.9590 | 11.4085 | 28.00 |
| Vanilla&nbsp;KV | 16K | 4 | 3.8573 | 3.8744 | 10.3943 | 10.4093 | 39.16 |
| Full prefill (KV Packet passes) | 16K | 4 | 1.8342 | 2.0782 | 10.9199 | 11.4116 | 28.08 |
| KV&nbsp;Packet | 16K | 4 | 3.8962 | 3.9142 | 10.4582 | 10.4729 | 39.00 |
| Full prefill (Vanilla passes) | 32K | 1 | 3.1124 | 3.3121 | 7.8862 | 8.0869 | 53.62 |
| Vanilla&nbsp;KV | 32K | 1 | 1.5407 | 1.5545 | 6.3136 | 6.3263 | 53.64 |
| Full prefill (KV Packet passes) | 32K | 1 | 3.0951 | 3.3037 | 7.8694 | 8.0755 | 53.62 |
| KV&nbsp;Packet | 32K | 1 | 1.5627 | 1.5774 | 6.3495 | 6.3634 | 53.48 |
| Full prefill (Vanilla passes) | 32K | 2 | 3.8670 | 4.7173 | 12.8666 | 13.3260 | 28.49 |
| Vanilla&nbsp;KV | 32K | 2 | 3.9245 | 3.9449 | 10.4954 | 10.5157 | 38.96 |
| Full prefill (KV Packet passes) | 32K | 2 | 3.8260 | 4.6409 | 12.8080 | 13.2392 | 28.63 |
| KV&nbsp;Packet | 32K | 2 | 3.9628 | 3.9822 | 10.5666 | 10.5846 | 38.77 |

| Node | Pass order | KV Packet vs Vanilla TTFT, by level | Median cold read per load, Vanilla / KV Packet (ms): concurrency 1; top level |
| --- | --- | ---: | ---: |
| `hotpotqa-32k` | KV Packet then Vanilla | c1/2: 0.987 / 0.991 | 1402.9 / 1418.9; 1855.1 / 1871.7 |
| `musique-32k` | Vanilla then KV Packet | c1/2: 0.986 / 0.988 | 1392.0 / 1409.2; 1853.0 / 1871.6 |
| `niah-32k` | KV Packet then Vanilla | c1/2: 0.986 / 0.991 | 1403.7 / 1420.2; 1854.2 / 1864.7 |
| `biography-32k` | Vanilla then KV Packet | c1/2: 0.984 / 0.991 | 1391.2 / 1409.9; 1853.7 / 1872.4 |
| `hotpotqa-16k` | Vanilla then KV Packet | c1/2/4: 0.997 / 0.985 / 0.991 | 510.5 / 511.1; 3132.1 / 3176.8 |
| `musique-16k` | KV Packet then Vanilla | c1/2/4: 1.001 / 0.986 / 0.990 | 515.5 / 513.0; 3132.9 / 3172.6 |
| `niah-16k` | Vanilla then KV Packet | c1/2/4: 0.985 / 0.987 / 0.990 | 576.8 / 583.7; 3082.3 / 3094.5 |
| `biography-16k` | KV Packet then Vanilla | c1/2/4: 1.009 / 0.988 / 0.990 | 515.8 / 507.9; 3148.6 / 3177.3 |

- KV Packet's median TTFT is within 1.4% of Vanilla's in every cell, and every
  node's ratio lies between 0.984 and 1.009, whichever method ran first. Its
  loads inject 134 to 267 more tokens each (16 adapter slots per document, plus
  the final partial block, which Vanilla does not inject). On the same disk its
  cold reads took from 1.5% less to 1.4% more time than Vanilla's, except at 16K
  concurrency 2, where they took 4% to 13% longer on three nodes without moving
  those nodes' TTFT ratios (0.986 to 0.988). TTC is within 0.7% of Vanilla's.
- Against full prefill, both cache methods cut median TTFT about 1.9 times at 16K
  and 2.0 times at 32K at concurrency 1. At concurrency 2 their TTFT matches full
  prefill's (every interval includes 1), and at 16K concurrency 4 it is about 2.1
  times higher: each cold load took about 3.1 s there, against about 0.5 s at
  concurrency 1, so on an L40S concurrent reads from the local disk, not
  prefill, set the cache methods' TTFT.
- The cache methods still finish 256-token responses 4% to 25% sooner than full
  prefill in every cell. Under concurrency their decode is faster (about 39
  against 28 tokens per second at 16K concurrency 4 and at 32K concurrency 2),
  as it does not share steps with other requests' long prefills.
- The cache arms' vLLM servers held 168,128 tokens of KV cache at 16K and
  168,352 at 32K, against the estimated 160,000, and full prefill's median TTFT
  in a node's second pass was within 5% of its first on every node at every
  level.
