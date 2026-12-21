# Benchmark Appendix

This appendix holds four sealed result folders, four latency results folders,
one cold-load probe, four KV Packet canary folders, one Attuner reproduction, and
two Attuner canaries:

| Folder | Contents |
| --- | --- |
| [`vllm-0271-publication-v1/`](vllm-0271-publication-v1/) | The campaign's `campaign-report.json` and `benchmark-publication-gate.json`, and their rendered `README.md`. The campaign ran on vLLM 0.30.0; `vllm-0271-publication-v1` is its sealed identifier. |
| [`vllm-0300-quality-v2/`](vllm-0300-quality-v2/) | `quality-v2-report.json`, the paired answer-quality report that replaces the campaign's score table as the measure of answer quality. |
| [`vllm-0300-auxiliary-latency-rerun/`](vllm-0300-auxiliary-latency-rerun/) | `auxiliary-latency-rerun.json`, the plan-coherent re-run of the storage, BF16, and A10G latency contrasts. |
| [`vllm-0300-bf16-quality-v2/`](vllm-0300-bf16-quality-v2/) | `quality-v2-report-kv-packet.json` and `quality-v2-report-vanilla.json`, the sealed Quality v2 reports of KV Packet and Vanilla KV against baseline prefill on the complete protocol with BF16 weights and KV, and `kv-packet-vanilla-paired.json`, the per-example record that pairs the two runs, with its verifier, pre-registration, and 46-chunk campaign plan. It decides KV Packet's `publication_evidence` lifecycle field. |
| [`vllm-0300-bf16-latency/`](vllm-0300-bf16-latency/) | `bf16-latency.json`, the per-request latency record of full prefill, Vanilla KV, and KV Packet with BF16 weights and KV at 8K, 16K, and 32K prompts and closed-loop concurrency 1, 2, and 4 where a 24 GB L4 fits them, with its verifier, input builder, pre-registration, amendment, and 24-job campaign plan. It is not sealed. |
| [`vllm-0300-bf16-latency-8k-pairs/`](vllm-0300-bf16-latency-8k-pairs/) | `bf16-latency-8k-pairs.json`, KV Packet against Vanilla KV at 8K prompts with both methods on the same node, which attributes KV Packet's 8K TTFT gap in the latency run to node disk speed, with its verifier, two-pass runner, pre-registration, amendment, and 8-node campaign plan. It is not sealed. |
| [`vllm-0300-bf16-latency-l40s/`](vllm-0300-bf16-latency-l40s/) | `bf16-latency-l40s.json`, KV Packet against Vanilla KV and full prefill on a 48 GB L40S at 16K prompts (concurrency 1, 2, and 4) and 32K prompts (concurrency 1 and 2), including the two cells an L4 cannot run, with both methods on the same node, with its verifier, two-pass runner, pre-registration, and 8-node campaign plan. It is not sealed. |
| [`vllm-0300-l40s-cold-load-probe/`](vllm-0300-l40s-cold-load-probe/) | `cold-load-probe.json`, a one-node probe of Cachet's layer-wise cold loader on the L40S, outside vLLM, of why loads that share a vLLM step slow each other at 16K prompts and concurrency 4: one load per job against three, at 8, 16, and 32 readers, from disk and from host RAM. Coinciding loads are held to the local disk's sustained rate, and payloads in host RAM remove that cost. With its verifier, probe script, pre-registration, and amendment. It is not sealed. |
| [`vllm-0300-l40s-resident-payloads/`](vllm-0300-l40s-resident-payloads/) | `resident-payloads.json`, Vanilla KV against full prefill at 16K prompts and concurrency 1, 2, and 4 on one dedicated L40S node, with payloads read cold from local disk and resident in host RAM on the same node. From host RAM, Vanilla KV's median TTFT is 1.46 times lower than full prefill's at concurrency 4, where from disk it is 2.06 times higher. With its verifier, two-pass runner, pre-registration, amendment, and 4-job campaign plan. It is not sealed. |
| [`kv-packet-upstream-reproduction/`](kv-packet-upstream-reproduction/) | The canary-level reproduction of KV Packet's upstream Qwen3-4B result with upstream's own code, which a method must pass before Cachet defines its contract. It is not a Cachet serving benchmark and is not sealed. |
| [`kv-packet-upstream-complete/`](kv-packet-upstream-complete/) | The same reproduction on every example of each dataset's evaluation set, in shards. It is not a Cachet serving benchmark and is not sealed. |
| [`kv-packet-quality-v2-canary/`](kv-packet-quality-v2-canary/) | A Transformers-only canary of upstream's KV Packet adapters against Cachet's Vanilla KV and full prefill under Cachet's Quality v2 prompts, with a fidelity check of Cachet's KV Packet generator. It is not a serving benchmark and is not sealed. |
| [`kv-packet-vllm-canary/`](kv-packet-vllm-canary/) | KV Packet's first vLLM runs through Cachet's release benchmark: engine validation, then paired baseline prefill, Vanilla KV, and KV Packet runs on the Transformers canary's examples. It decides KV Packet's `engine_validation` and `live_canary` lifecycle fields and is not sealed. |
| [`attuner-upstream-reproduction/`](attuner-upstream-reproduction/) | `attuner-upstream-reproduction.json`, the reproduction of Attuner's Qwen3-4B results with the authors' code. It decides Attuner's `upstream_reproduction` lifecycle field (reproduced: Attuner scores 59.22 F1 on MuSiQue against the paper's 58.06, 10.48 above per-document reuse without an adapter). Its position ablation decides that the adapter for Cachet's model trains on true positions. With its verifier, job driver, pre-registration, amendments, and ablation patch. It is not a Cachet serving benchmark and is not sealed. |
| [`attuner-quality-v2-canary/`](attuner-quality-v2-canary/) | `attuner-quality-v2-canary.json`, the Transformers canary of Attuner adapters trained for Qwen3-4B-Instruct-2507 on Cachet's Quality v2 prompts and Vanilla KV segmentation, against Vanilla KV and full prefill on 654 examples (G1 passed: Attuner beats Vanilla KV by 0.16 exact match on HotpotQA and 0.055 on MuSiQue). With its verifier, harness (adapted from the authors' Apache-2.0 code), training-data builder, job driver, pre-registration, and campaign plan. It is not a serving benchmark and is not sealed. |
| [`attuner-vllm-canary/`](attuner-vllm-canary/) | `attuner-vllm-canary.json`, Attuner's first vLLM runs through Cachet's release benchmark on one L40S node: engine validation, then paired baseline prefill, Vanilla KV, and Attuner runs on the Transformers canary's HotpotQA and MuSiQue examples, with Attuner's cache arm serving its merged checkpoint. Both passed: every Attuner load injected its whole cached prefix into the checkpoint its artifacts name, and Attuner beat Vanilla KV by 0.170 exact match on HotpotQA and 0.060 on MuSiQue, matching the Transformers canary within 0.005. With its verifier, pre-registration, amendment, and campaign plan. It decides Attuner's `engine_validation` and `live_canary` lifecycle fields and is not sealed. |

The campaign folder is valid only when it contains exactly the canonical
`README.md`, `campaign-report.json`, and `benchmark-publication-gate.json`, the
gate binds the report, and the governed tables in the
[benchmark root](../) byte-match their sealed rendering. The later Quality v2,
auxiliary re-run, and BF16 Quality v2 records are checked the same way against
their own regions in the benchmark root, and none changes the campaign report or
gate.
[`../verify_sealed_records.py`](../verify_sealed_records.py) runs these checks.

Superseded result folders are not retained. Do not commit raw Databricks responses, credentials, wheels, logs,
generated datasets, prompt payloads, or local scratch output. The report shape
and sanitization boundary are documented in
[`../_template/README.md`](../_template/README.md).
