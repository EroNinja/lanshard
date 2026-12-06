"""RQ1 on real separate machines: the same workload under several plans, in one session.

This process is the coordinator (bound to the LAN), starts one local worker, and waits for the other
laptops to join over Wi-Fi (``python -m lanshard.worker --coordinator <ip>:29500`` or the control panel's
Join). After bootstrap it installs each plan in ``--sequence`` live, without restarting anyone, replays
the RQ1 workload with the same seed, and saves one results folder per step:

    python bench/serve_real.py --advertise 172.20.10.4 --workers 2 --local-id rtx \
        --sequence memory,latency,solo:rtx,solo:mac,memory,latency

``memory`` / ``latency`` / ``even`` are partitioning policies over all nodes; ``solo:<node>`` runs the whole
model on that node alone (through LANShard, so the scheduler and API path are the same). Drift
handling is off so each plan stays fixed during its step. Metrics come from bench/common.py, exactly as
in bench/serve.py, but over the real network (no emulation).
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time

from common import ROOT, build_workload, replay, results_dir, save_json, summarize

from lanshard.coordinator import Coordinator, DriftConfig, SchedulerConfig


def start_local_worker(args, out: str) -> subprocess.Popen:
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)
    cmd = [sys.executable, "-m", "lanshard.worker", "--coordinator", f"{args.advertise}:{args.port}",
           "--node-id", args.local_id, "--advertise", args.advertise, "--profile-budget", str(args.profile_budget)]
    if args.local_device:
        cmd += ["--device", args.local_device]
    if args.local_mem_limit_gb:
        cmd += ["--mem-limit-gb", str(args.local_mem_limit_gb)]
    log = open(os.path.join(out, "logs", f"{args.local_id}.log"), "w")
    env = dict(os.environ, PYTHONPATH=ROOT + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONUNBUFFERED="1")
    return subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)


def plan_for(coord: Coordinator, step: str):
    if step.startswith("solo:"):
        keep = step.split(":", 1)[1]
        others = {n.node_id for n in coord.alive_nodes() if n.node_id != keep}
        return coord.compute_plan("latency", exclude=others)
    return coord.compute_plan(step)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--advertise", required=True, help="this laptop's Wi-Fi IP")
    ap.add_argument("--port", type=int, default=29500)
    ap.add_argument("--workers", type=int, required=True, help="total workers, including the local one")
    ap.add_argument("--local-id", default="local", help="node id of the worker started here ('' = none)")
    ap.add_argument("--local-device")
    ap.add_argument("--local-mem-limit-gb", type=float)
    ap.add_argument("--sequence", default="memory,latency,memory,latency")
    ap.add_argument("--rate", type=float, default=1.5)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=4)
    ap.add_argument("--min-prompt", type=int, default=100)
    ap.add_argument("--max-prompt", type=int, default=1000)
    ap.add_argument("--prompt-median", type=float, default=300)
    ap.add_argument("--min-out", type=int, default=50)
    ap.add_argument("--max-out", type=int, default=300)
    ap.add_argument("--out-median", type=float, default=120)
    ap.add_argument("--kv-budget", type=int, default=16384)
    ap.add_argument("--profile-budget", type=float, default=8.0)
    ap.add_argument("--overhead-gb", type=float, default=0.3)
    ap.add_argument("--out", help="parent folder (default results/<stamp>-serve-real)")
    args = ap.parse_args(argv)

    out = args.out or results_dir("serve-real")
    steps = [s.strip() for s in args.sequence.split(",") if s.strip()]
    first = steps[0] if not steps[0].startswith("solo:") else "latency"
    coord = Coordinator(args.model, transport="tcp", host="0.0.0.0", port=args.port, advertise=args.advertise,
                        policy=first, sched=SchedulerConfig(kv_token_budget=args.kv_budget),
                        drift=DriftConfig(enabled=False), netem=None, profile_budget_s=args.profile_budget,
                        overhead_gb=args.overhead_gb).start()
    local = start_local_worker(args, out) if args.local_id else None
    print(f"coordinator up; other laptops join {args.advertise}:{args.port}", flush=True)
    try:
        coord.bootstrap(args.workers, timeout=1800, policy=first)
        save_json(os.path.join(out, "devices.json"), coord.device_table())
        wl = build_workload(coord.tokenizer, args.n, args.seed, prompt_range=(args.min_prompt, args.max_prompt),
                            out_range=(args.min_out, args.max_out), prompt_median=args.prompt_median,
                            out_median=args.out_median)
        if args.warmup:
            replay(coord, wl[: args.warmup], float("inf"), args.seed)
        index = []
        for i, step in enumerate(steps):
            plan = plan_for(coord, step)
            if not coord.install_plan(plan) or coord.active_version != plan.version:
                raise RuntimeError(f"could not install plan for step {step}")
            time.sleep(2.0)
            coord.reset_metrics()
            time.sleep(1.2)
            t0 = time.strftime("%H:%M:%S")
            wall = replay(coord, wl, args.rate, args.seed)
            time.sleep(1.5)  # let final node stats arrive
            summary = summarize(coord, wall)
            summary.update(step=step, started=t0, config=vars(args))
            sub = os.path.join(out, f"{i + 1:02d}-{step.replace(':', '-')}")
            coord.export(sub, {"summary": summary})
            save_json(os.path.join(sub, "summary.json"), summary)
            row = {"step": step, "started": t0, "plan": summary["plan"],
                   "throughput_tok_s": round(summary["throughput_tok_s"], 1),
                   "tpot_p50_ms": round(summary["tpot_ms"]["p50"], 1), "tpot_p99_ms": round(summary["tpot_ms"]["p99"], 1),
                   "ttft_p50_ms": round(summary["ttft_ms"]["p50"], 1), "ttft_p99_ms": round(summary["ttft_ms"]["p99"], 1),
                   "bubble": round(summary["mean_bubble_ratio"], 3) if summary["mean_bubble_ratio"] is not None else None,
                   "wall_s": round(wall, 1)}
            index.append(row)
            print(json.dumps(row), flush=True)
            save_json(os.path.join(out, "index.json"), index)
        print("results:", out, flush=True)
    finally:
        coord.shutdown()
        if local is not None and local.poll() is None:
            time.sleep(0.5)
            local.kill()


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(asctime)s [coord] %(levelname)s %(message)s")
    main()
