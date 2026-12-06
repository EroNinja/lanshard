# RQ1 on real separate machines: RTX 4060 laptop (CUDA) + MacBook (MPS)

2026-12-05, 20:02 to 20:13. `bench/serve_real.py` on the Windows laptop (coordinator + local worker `rtx`),
the Mac (`omer-macbook-pro`) joined over an iPhone hotspot. One session: the Mac joined once and every
plan was installed live (6 switches, each staged in under 1 s, no failures). Qwen2.5-0.5B-Instruct, FP16 on
both GPUs, TCP, **no memory caps** (real free memory: RTX 6.9 GB, Mac 3.4 to 3.5 GB), drift handling off.

Workload = the RQ1 one: 40 requests, ShareGPT-like synthetic lengths (prompts 100 to 1000, median 300;
outputs 50 to 300, median 120; EOS ignored, 6635 generated tokens per step), Poisson arrivals at 1.5 req/s
(above saturation), seed 0, 4 warm-up requests once. Metrics from `bench/common.py`, as in `bench/serve.py`.

## Results

| Step | Plan | Throughput | TPOT p50 / p99 | TTFT p50 / p99 | Bubble | Wall |
|---|---|---|---|---|---|---|
| 1 memory | rtx[0:16] -> mac[16:24] | 79.9 tok/s | 240 / 310 ms | 258 / 7254 ms | 0.40 | 83.0 s |
| 2 latency (ours) | rtx[0:9] -> mac[9:24] | **117.1 tok/s** | 127 / 161 ms | 186 / 477 ms | 0.28 | 56.7 s |
| 3 RTX alone | rtx[0:24] | 61.0 tok/s | 350 / 444 ms | 322 / 18952 ms | 0.52 | 108.7 s |
| 4 Mac alone | mac[0:24] | **146.4 tok/s** | 63 / 71 ms | 158 / 445 ms | 0.57 | 45.3 s |
| 5 memory | rtx[0:16] -> mac[16:24] | 79.2 tok/s | 246 / 321 ms | 233 / 7135 ms | 0.40 | 83.8 s |
| 6 latency (ours) | rtx[0:9] -> mac[9:24] | **114.1 tok/s** | 137 / 167 ms | 198 / 504 ms | 0.29 | 58.1 s |

**RQ1 holds on real hardware:** measured-time partitioning beat memory-proportional partitioning by
**+47% and +44%** in two same-session, same-seed pairs (mean 115.6 vs 79.6 tok/s), with TPOT about halved
and p99 TTFT 14x lower. Repeats agree within 1 to 3% (79.9 / 79.2 and 117.1 / 114.1), much tighter than the
single-laptop runs, which throttled. Memory went first in both pairs.

**But the Mac alone was fastest (146.4 tok/s), and the planner did not predict it** (it predicted a 22.3 ms
bottleneck for the split vs 35.2 ms for the Mac alone). Two-laptop "ours" was 1.92x the RTX alone and
0.80x the Mac alone.

## Why the Mac alone won (diagnosis from `*/summary.json`, not a controlled experiment)

| Step | Decode micro-batch, mean size | Loop p50 | Busy fraction |
|---|---|---|---|
| 1 memory | 6.6 | 150 ms | rtx 0.88 (16 layers), mac 0.33 (8) |
| 2 latency | 4.3 | 86 ms | rtx 0.83 (9 layers), mac 0.60 (15) |
| 3 RTX alone | 7.1 | 226 ms | rtx 0.96 (24) |
| 4 Mac alone | 4.2 | 46 ms | mac 0.86 (24) |

- Not batch size: the planner priced stages at batch 4, and real decode micro-batches averaged 4.2 to 4.6.
- In "ours" the RTX was the real bottleneck: busy 83% with 9 layers while the Mac was busy 60% with 15,
  so under load an RTX layer cost about 2.3x a Mac layer, where the profile said 1.7x (batch 4).
- Most likely cause: the **coordinator runs on the RTX laptop and computes the embedding, the LM head
  (151,936 x 896, the largest matrix in this model) and sampling on the same GPU**, competing with the RTX
  worker. The planner does not count this work. In "Mac alone" the head stays on the RTX and all 24 layers
  run on the Mac, which is itself a well-balanced two-device split.
- Windows GPU scheduling under contention may add to it; not separated here.

So for a model that fits on one device, placing the head is as important as placing the layers.
Pipelining across laptops is for models that fit on no single device, or as here, when the split also
separates the head from the layers.

## Caveats

- One session, one model (0.5B), one pair of machines; the 0.5B fits on either laptop, so no step
  needed the pipeline for memory.
- The coordinator's device was not varied (it used CUDA on the RTX laptop). A follow-up should cost the
  head in the planner, or run it on CPU or on the other machine, and repeat.
- Memory-first order in both pairs; no interleaving of order.
- Mac: Apple M1 Pro, 16 GB, macOS 15.6.1, torch 2.15.0, transformers 5.26.0 (reported at 20:36 the same
  evening; assumed unchanged for this run). The Mac worker log for this run was not collected.

## Files

- `index.json`: one row per step. `devices.json`: device table at bootstrap.
- `0N-<step>/`: `summary.json`, `requests.csv`, `microbatches.csv`, `node_stats.csv`, `run.json` per step.
- `logs/coordinator.log`, `logs/rtx.log`.
