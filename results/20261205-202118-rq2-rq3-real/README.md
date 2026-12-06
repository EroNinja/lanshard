# RQ3 and RQ2 on real separate machines: RTX 4060 laptop (CUDA) + MacBook (MPS)

2026-12-05, 20:21 to 20:36, one session: `bench/sustained_real.py` on the Windows laptop (coordinator +
worker `rtx`), the Mac (`omer-macbook-pro`, 172.20.10.3) joined once over an iPhone hotspot and also ran
the RQ3 echo (Mac: Apple M1 Pro, 16 GB, macOS 15.6.1 (24G90), Python 3.12.11, torch 2.15.0, transformers 5.26.0, reported by Omer at 20:36). RQ3 ran first, on the idle cluster; then RQ2's two variants. Qwen2.5-0.5B-Instruct, FP16,
TCP, no memory caps. Initial plan `mac[0:16] -> rtx[16:24]` (bottleneck 23.8 ms). The RTX profiled at
1.54 ms/layer (batch 1) this session vs 1.34 ms 20 minutes earlier (warmer), the Mac at 1.07 ms as before.

## RQ3: per-hop transport cost over real Wi-Fi

`bench/rq3_transport.py`, client on Windows, echo on the Mac, FP16 payloads, 400 pings (30 for 1 and
4 MB) after 5 warm-up. TCP and gRPC ran about a minute apart, so part of their difference is the Wi-Fi.

| Payload | TCP RTT p50 / p99 | gRPC RTT p50 / p99 | gRPC minus TCP (p50) | ser + deser TCP / gRPC |
|---|---|---|---|---|
| 8 KB (decode hop) | 17.1 / 32.4 ms | 19.3 / 32.2 ms | +2.2 ms | 0.21 / 0.36 ms |
| 16 KB | 16.6 / 32.9 ms | 21.1 / 33.0 ms | +4.5 ms | 0.17 / 0.48 ms |
| 64 KB | 18.6 / 36.6 ms | 20.3 / 36.2 ms | +1.7 ms | 0.13 / 0.34 ms |
| 1 MB (about one 512-token prefill hop) | 108 / 146 ms | 111 / 151 ms | +2.4 ms | 0.19 / 3.2 ms |
| 4 MB | 382 / 510 ms | 479 / 783 ms | +96 ms | 0.28 / 9.8 ms |

- Real Wi-Fi is slower at the median than the old emulation (17 ms vs 7.5 to 8.5 ms RTT for 8 KB) but
  similar at the tail (p99 32 ms vs 37 to 43 ms). Large transfers: about 150 to 175 Mbps.
- gRPC adds about 2 ms per decode-size hop, inside the jitter (the p99s are equal); its serialization
  cost only matters from about 1 MB up. The conclusion of the loopback study holds on real Wi-Fi:
  raw TCP is cheapest, and the network, not the transport, dominates.
- **Gloo failed**: the two-host process group never formed (`torch.distributed.DistNetworkError:
  Unknown error` on the Windows side; `rq3/rq3-gloo.log`). Earlier notes already flagged Gloo address
  resolution on this laptop (Docker/WSL adapters) and Gloo on macOS. The Mac's echo aborted at the same
  moment (`gloo::EnforceNotMet ... Cannot close pair while waiting on connection`, exit 134;
  `rq3/rq3-echo-mac.log`). Not investigated further.

## RQ2: static plan vs drift-triggered repartitioning

12 closed-loop clients, RQ1-style lengths, 300 s per variant; at 100 s the Mac's worker is slowed 2.5x
(`set_slowdown`, the wall-clock emulation used in the single-laptop RQ2). Static first, then drift on,
with the slowdown removed, drift state cleared and the initial plan reinstalled in between.

| Throughput (tok/s) | 40 to 100 s | 100 to 140 s | 140 to 180 s | 180 to 240 s | 240 to 295 s | Tokens in 200 s after throttle |
|---|---|---|---|---|---|---|
| Static plan | 111.9 | 56.9 | 59.5 | 58.2 | 57.3 | 11,589 |
| Drift on | 103.6 | 52.8 | 53.7 | 56.5 | 55.1 | 10,990 |

What the drift path did (all from `logs/coordinator.log`):
- Detected the slowdown 37.7 s after it began, but estimated it at 3.71x (true 2.5x).
- Accepted a staged plan (predicted 88.5 -> 45.3 ms bottleneck): `mac[0:8] -> rtx[8:24]`, switched in
  0.2 s with no admission pause, 11 requests migrated by re-prefill, 1 drained.
- 79 s later re-estimated 4.84x and moved one more layer: `mac[0:7] -> rtx[7:24]`, 0.09 s, 7 migrated,
  5 drained. The Mac's own log (`logs/mac-worker.log`) shows `released v2; holding 8 layers` and
  `released v3; holding 7 layers` with no warnings or errors: the MPS release path, including the new
  `torch.mps.empty_cache()`, ran on a real Mac under load. Freed memory itself was not measured.

**Result: on real hardware the re-split did not improve throughput.** Relative to its own pre-throttle
rate the drift-on variant kept 53% vs 51% for the static plan; in absolute terms it was 5% lower after the
throttle, but it also started 7% lower before any throttle (order effect or warming, not separated).

Why (diagnosis, not a controlled experiment): after the re-split the RTX held 17 layers and was busy 82%
of the time (static: 8 layers, 54%), so it became the bottleneck. Two known gaps compound:
1. The planner does not cost the coordinator's embedding, LM head and sampling, which run on the RTX
   laptop's GPU (the RQ1 real-hardware run found the same).
2. The slowdown estimate overshoots (3.71x, then 4.84x, for 2.5x), pushing more layers to the RTX.

The single-laptop RQ2 (+10% steady state, one run) is therefore not reproduced on real machines.

## Caveats

- One run per variant, one session, 300 s variants (the proposal asks for 30 minutes); static went first.
- The throttle is emulated (worker sleeps), not real thermal throttling.
- RQ3: TCP and gRPC measured a minute apart on a shared phone hotspot; no repeats.

## Files

- `rq3/tcp`, `rq3/grpc`: `pings.csv` + `summary.json` per backend; `rq3/rq3-*.log` (including the Gloo error).
- `drift-off/`, `drift-on/`: per-variant `summary.json` (with the 5 s throughput series and events),
  `requests.csv`, `microbatches.csv`, `node_stats.csv`, `drift.csv`, `tokens.json`, `run.json`.
- `index.json`, `devices.json`, `logs/coordinator.log`, `logs/rtx.log`, `logs/mac-worker.log` (from Omer),
  `rq3/rq3-echo-mac.log` (from Omer).
