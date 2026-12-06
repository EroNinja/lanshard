# First real two-laptop run: NVIDIA (CUDA) + Apple silicon (MPS)

2026-12-05, about 19:35. One Qwen2.5-0.5B-Instruct served by two physically separate laptops over a phone
hotspot, started with the control panel (`python -m lanshard.app`), branch `feature/mps-mixed-precision-app`.

## Setup

| | Host laptop | Mac |
|---|---|---|
| Node id | `rtx` | `omer-macbook-pro` |
| Device | NVIDIA GeForce RTX 4060 Laptop GPU, CUDA | Apple GPU (MPS) |
| OS | Windows 11 (reported as "Windows 10") | macOS 15.6.1 (Darwin 24.6.0), Apple M1 Pro, 16 GB |
| Software | Python 3.10.11, torch 2.13.0+cu126, transformers 5.13.1 | Python 3.12.11, torch 2.15.0, transformers 5.26.0 (reported at 20:36, assumed unchanged) |
| Memory reported | 1.1 GB (capped with `--mem-limit-gb 1.1`) | 3.55 GB (66% of free RAM) |
| Role | coordinator + worker | worker |

Network: iPhone hotspot, 172.20.10.0/28. Coordinator on the host. Wire dtype FP16, transport TCP.

## Results

**Profiles (per decoder layer):**

| | Mac (MPS) | RTX 4060 (CUDA) |
|---|---|---|
| Decode, batch 1 | 1.04 ms | 1.47 ms |
| Decode, batch 8 | 1.68 ms | 4.19 ms |
| Prefill, per token | 0.0131 ms | 0.0068 ms |

**RTT** (median of the join-time probe): coordinator to Mac 14.8 ms, RTX to Mac 15.5 ms, Mac to coordinator
12.2 ms; on-host hops 0.04 ms.

**Plan:** `rtx[0:8] -> omer-macbook-pro[8:24]`, bottleneck 21.8 ms. The RTX share is set by the 1.1 GB
cap (0.6 GB coordinator overhead reserve leaves room for 8 layers of 28.4 MB weights + KV reserve).

**Chat:** "Explain pipeline parallelism in two sentences." First text after 0.1 s, 28 tokens in 1.3 s
(`panel_serving_chat.jpg`).

**Greedy token agreement** (`agreement.py`, `agreement.json`; 8 chat prompts, up to 64 new tokens,
temperature 0, compared with stock transformers on the host with repetition penalty off):

| Reference | Exact matches | First differing token where not exact |
|---|---|---|
| transformers FP16 on CUDA (one GPU) | 7 / 8 | 55 |
| transformers FP32 on CPU | 5 / 8 | 28, 44, 47 |

So a CUDA + MPS pipeline gives the same text as one GPU on most prompts; differences appear late and are
the size of FP16 rounding, as the CPU-only mixed-precision tests predicted. Eight prompts is a small
sample, and this run cannot say whether the one FP16 mismatch comes from the MPS kernels or the FP16 hop.

## Long prompts (second session, 19:48)

Same two laptops, host restarted with the coordinator fix; the plan came out `rtx[0:9] ->
omer-macbook-pro[9:24]` (bottleneck 23.6 ms; the Mac profiled slightly slower than at 19:35).
`long_prompts.py` / `long_prompts.json`: slices of `REPORT.md` + `docs/REVIEW.md` with a summarize
instruction, 128 new tokens, temperature 0, one request at a time, streaming API. This exercises the
continued-chunk attention path (explicit boolean mask) on MPS for the first time, and 512-token hops of
about 0.9 MB over Wi-Fi.

| Prompt tokens | Prefill chunks | Time to first token | Total | Decode rate | vs transformers FP16 CUDA | vs FP32 CPU |
|---|---|---|---|---|---|---|
| 642 | 2 | 0.57 s | 6.2 s | 22.6 tok/s | exact | exact |
| 1542 | 4 | 1.27 s | 7.65 s | 19.9 tok/s | differs at token 101 | differs at token 101 |
| 3042 | 6 | 1.77 s | 8.22 s | 19.7 tok/s | exact | exact |

The one difference is a formatting near-tie: the cluster opened an indented sub-bullet where
transformers continued the line, with the same words. Both transformers references agree with each
other there, so it comes from the pipeline (MPS kernels, the FP16 hop or chunked attention); this run
cannot say which. No errors or MPS fallbacks appeared in the host logs; the Mac's log was not collected.

## What went wrong first (kept for honesty)

1. **First attempt (19:28):** the Mac joined, then sent no heartbeat for 74.6 s, so the coordinator
   declared it lost. The coordinator then crashed (`BrokenPipeError`) sending a profile request to the
   dropped node, which also killed the host's worker. **Fixed** in `coordinator.py`: `bootstrap` now waits
   for a lost worker to rejoin and profiles only nodes without a profile; `profile_all` skips dead nodes.
   Checked by a local replay (a worker killed before profiling, then rejoining).
   **Why the Mac went silent is unknown:** its worker log was not collected. The second attempt (19:35)
   showed no silence.
2. In the first attempt the RTX profile took 102 s (budget 15 s); in the second, 21 s. Cause unknown.
3. The coordinator took about 30 s to start in the first attempt (about 2 s in earlier runs). Cause
   unknown; internet to Hugging Face measured fine (0.4 s) right after.

## Files

- `status.json`: `/status` from the coordinator while serving (plan, profiles, RTT, stats).
- `coordinator.log`, `rtx-worker.log`: host-side logs from the panel (second attempt).
- `panel_serving_chat.jpg`: the control panel serving, with the chat answer.
- `agreement.py`, `agreement.json`: the token agreement check and its raw outputs.
- `long_prompts.py`, `long_prompts.json`: the long-prompt check and its raw outputs.

Not collected: the Mac's worker log for this run. Mac chip, RAM and versions were reported later the same evening.
