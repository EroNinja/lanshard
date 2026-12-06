"""RQ2 on real separate machines: static plan vs drift-triggered repartitioning, in one session.

This process is the coordinator (bound to the LAN), starts one local worker, and waits for the other
laptops to join over Wi-Fi. Then, for each variant in ``--modes`` (default: off, then on), it runs
closed-loop load (``--concurrency`` clients) for ``--duration`` seconds and slows ``--node`` by
``--factor`` at ``--throttle-at`` (the worker's wall-clock slowdown emulation, as in bench/sustained.py).
Between variants the slowdown is removed, the drift state is cleared and the initial plan reinstalled,
so remote workers join only once.

    python bench/sustained_real.py --advertise 172.20.10.4 --workers 2 --local-id rtx --node omer-macbook-pro

Optional ``--rq3-peer <mac-ip>:29600`` runs bench/rq3_transport.py against a remote echo once the
cluster is up but before any load, so the RQ3 numbers are taken on the same network, idle.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import subprocess
import sys
import threading
import time

from common import ROOT, build_workload, results_dir, save_json, summarize, throughput_series
from serve_real import start_local_worker
from sustained import closed_loop, transition_cost

from lanshard.coordinator import Coordinator, DriftConfig, SchedulerConfig


def run_rq3(args, out: str):
    """One client run per backend against a remote echo that restarts after each backend."""
    for b in args.rq3_backends.split(","):
        cmd = [sys.executable, os.path.join(ROOT, "bench", "rq3_transport.py"), "--peer", args.rq3_peer,
               "--backends", b, "--bind", args.advertise, "--sizes", args.rq3_sizes, "--tag", f"wifi-real-{b}"]
        print(f"[rq3] {b}: {' '.join(cmd[2:])}", flush=True)
        with open(os.path.join(out, f"rq3-{b}.log"), "w") as log:
            try:
                subprocess.run(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=args.rq3_timeout)
            except subprocess.TimeoutExpired:
                print(f"[rq3] {b}: timed out after {args.rq3_timeout}s", flush=True)
        print(f"[rq3] {b}: done, see {log.name}", flush=True)
        time.sleep(args.rq3_gap)  # the remote echo restarts for the next backend


def reset_between(coord: Coordinator, node: str, initial_policy: str):
    """Undo a variant: no slowdown, no drift state, the initial plan installed again."""
    coord.drift.enabled = False
    coord.set_slowdown(node, 1.0)
    time.sleep(12)  # the worker's ratio is a 10 s rolling median
    with coord.lock:
        coord.scale = {}
    for n in coord.nodes.values():
        n.baseline, n.calib_t0, n.over_since, n.under_since = None, None, None, None
        n.calib = type(n.calib)()
    plan = coord.compute_plan(initial_policy)
    if not coord.install_plan(plan) or coord.active_version != plan.version:
        raise RuntimeError("could not reinstall the initial plan")


def run_variant(coord, args, wl, drift_on: bool, out_root: str):
    tag = "drift-on" if drift_on else "drift-off"
    out = os.path.join(out_root, tag)
    coord.drift.enabled = drift_on
    coord.reset_metrics()
    coord.events = []
    time.sleep(1.2)
    t0 = time.time()
    coord.t_start = t0
    stop_at = t0 + args.duration

    def throttle():
        time.sleep(args.throttle_at)
        coord.set_slowdown(args.node, args.factor)

    threading.Thread(target=throttle, daemon=True).start()
    closed_loop(coord, wl, args.concurrency, stop_at, args.seed)
    wall = time.time() - t0
    time.sleep(1.5)
    summ = summarize(coord, wall)
    toks = [t - t0 for t in coord.token_log]
    times, tput = throughput_series(toks, args.bin, args.duration)
    pre = [v for t, v in zip(times, tput) if 0.4 * args.throttle_at <= t < args.throttle_at]
    post = [v for t, v in zip(times, tput) if args.throttle_at + args.sustain + 30 <= t < args.duration - args.bin]
    trig = next((e["t"] for e in coord.events if e["event"] == "replan_trigger"), None)
    summ.update(tag=tag, throughput_pre=statistics.mean(pre) if pre else None,
                throughput_post=statistics.mean(post) if post else None,
                tokens_after_throttle=sum(1 for t in toks if args.throttle_at <= t < args.duration),
                detect_s=(trig - args.throttle_at) if trig is not None else None,
                transition=transition_cost(times, tput, args.throttle_at, coord.events, args.bin),
                series={"t": times, "tok_s": tput}, events=list(coord.events), config=vars(args))
    coord.export(out, {"summary": {k: v for k, v in summ.items() if k != "series"}})
    save_json(os.path.join(out, "summary.json"), summ)
    row = {"variant": tag, "pre_tok_s": summ["throughput_pre"], "post_tok_s": summ["throughput_post"],
           "tokens_after_throttle": summ["tokens_after_throttle"], "detect_s": summ["detect_s"],
           "switch_t": summ["transition"]["switch_t"], "plan_at_end": summ["plan"]}
    print(json.dumps(row, default=lambda x: round(x, 2) if isinstance(x, float) else x), flush=True)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--advertise", required=True)
    ap.add_argument("--port", type=int, default=29500)
    ap.add_argument("--workers", type=int, required=True)
    ap.add_argument("--local-id", default="local")
    ap.add_argument("--local-device")
    ap.add_argument("--local-mem-limit-gb", type=float)
    ap.add_argument("--policy", default="latency")
    ap.add_argument("--modes", default="off,on")
    ap.add_argument("--node", required=True, help="node to slow down")
    ap.add_argument("--factor", type=float, default=2.5)
    ap.add_argument("--duration", type=float, default=300)
    ap.add_argument("--throttle-at", type=float, default=100)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--threshold", type=float, default=0.25)
    ap.add_argument("--sustain", type=float, default=30)
    ap.add_argument("--calib", type=float, default=15)
    ap.add_argument("--bin", type=float, default=5)
    ap.add_argument("--kv-budget", type=int, default=16384)
    ap.add_argument("--profile-budget", type=float, default=8)
    ap.add_argument("--overhead-gb", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rq3-peer", help="host:port of a remote rq3_transport.py echo; runs RQ3 first")
    ap.add_argument("--rq3-backends", default="tcp,grpc,gloo")
    ap.add_argument("--rq3-sizes", default=",".join(str(s) for s in (8 << 10, 16 << 10, 64 << 10, 1 << 20, 4 << 20)))
    ap.add_argument("--rq3-timeout", type=float, default=600)
    ap.add_argument("--rq3-gap", type=float, default=10)
    ap.add_argument("--out")
    args = ap.parse_args(argv)

    out = args.out or results_dir(f"rq2-real-{int(args.duration)}s")
    drift = DriftConfig(enabled=False, threshold=args.threshold, sustain_s=args.sustain, calib_s=args.calib,
                        cooldown_s=args.sustain)
    coord = Coordinator(args.model, transport="tcp", host="0.0.0.0", port=args.port, advertise=args.advertise,
                        policy=args.policy, sched=SchedulerConfig(kv_token_budget=args.kv_budget), drift=drift,
                        netem=None, profile_budget_s=args.profile_budget, overhead_gb=args.overhead_gb).start()
    local = start_local_worker(args, out) if args.local_id else None
    print(f"coordinator up; other laptops join {args.advertise}:{args.port}", flush=True)
    try:
        coord.bootstrap(args.workers, timeout=1800, policy=args.policy)
        save_json(os.path.join(out, "devices.json"), coord.device_table())
        if args.rq3_peer:
            run_rq3(args, out)
        wl = build_workload(coord.tokenizer, 200, args.seed, prompt_range=(100, 1000), out_range=(50, 300),
                            prompt_median=300, out_median=120)
        rows = []
        for i, m in enumerate(args.modes.split(",")):
            if i:
                reset_between(coord, args.node, args.policy)
            rows.append(run_variant(coord, args, wl, m.strip() == "on", out))
            save_json(os.path.join(out, "index.json"), rows)
        print("results:", out, flush=True)
    finally:
        coord.shutdown()
        if local is not None and local.poll() is None:
            time.sleep(0.5)
            local.kill()


if __name__ == "__main__":
    logging.basicConfig(level="INFO", format="%(asctime)s [coord] %(levelname)s %(message)s")
    main()
