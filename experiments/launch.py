"""Launch a sweep of closed-loop runs: every (method config, delay, noise) runs on the same
episode set, split across the available policy servers. Resumable (finished episodes skipped).

Usage:
  python -m experiments.launch --sweep sweeps/main.json --ports 8200-8203,8210-8213
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pathlib
import subprocess
import sys
import time

CODE = pathlib.Path(__file__).resolve().parents[1]
SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]


def parse_ports(s):
    """'8200-8203,8210' or '8300*12,8301*12' (a port repeated = several workers on one server)."""
    out = []
    for part in s.split(","):
        if "*" in part:
            port, k = part.split("*")
            out += [int(port)] * int(k)
        elif "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--ports", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--stall_min", type=float, default=15.0,
                    help="kill a worker whose log has been silent this long (EGL/driver hangs); retried next pass")
    args = ap.parse_args()
    sweep = json.load(open(args.sweep))
    ports = parse_ports(args.ports)
    root = pathlib.Path(os.path.expandvars(sweep["out_root"]))
    episodes = sweep["episodes"]               # list of episode indices per task
    suites = sweep.get("suites", SUITES)
    jobs = [(s, t, e) for s in suites for t in range(10) for e in episodes]
    runs = []
    for cfg, delay, noise in itertools.product(sweep["methods"], sweep["delays"], sweep.get("noises", [0.0])):
        name = f"{cfg['label']}_d{delay}_n{noise}"
        runs.append((name, cfg, delay, noise))
    # queue of (run, shard) work items; each worker process handles one shard of one run
    n_shards = len(ports)
    queue = [(r, k) for r in runs for k in range(n_shards)]
    active = {}

    def shard_done(out, k):
        return all((out / "episodes" / f"{s}_t{t:02d}_e{e:02d}.done").exists() for s, t, e in jobs[k::n_shards])

    while queue or active:
        for slot, port in enumerate(ports):
            if slot in active:
                p, name, k, logpath = active[slot]
                if p.poll() is not None:
                    del active[slot]
                elif time.time() - os.path.getmtime(logpath) > 60 * args.stall_min:
                    p.kill()
                    print(time.strftime("%H:%M:%S"), "WATCHDOG killed stalled worker", name, "shard", k, flush=True)
                    del active[slot]
            while slot not in active and queue:
                (name, cfg, delay, noise), k = queue.pop(0)
                out = root / name
                out.mkdir(parents=True, exist_ok=True)
                if shard_done(out, k):
                    continue
                jf = out / f"jobs_{k}.txt"
                with open(jf, "w") as f:
                    for j in jobs[k::n_shards]:
                        f.write(" ".join(map(str, j)) + "\n")
                cmd = [args.python, "-m", "experiments.run_libero", "--port", str(port), "--jobs", str(jf),
                       "--out", str(out), "--method", cfg["method"], "--method_kwargs", json.dumps(cfg.get("kwargs", {})),
                       "--delay", str(delay), "--noise", str(noise)]
                if sweep.get("save_traj"):
                    cmd.append("--save_traj")
                logpath = out / f"worker_{k}.log"
                log = open(logpath, "a")
                env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           NUMBA_NUM_THREADS="1", PYTHONUNBUFFERED="1", MUJOCO_EGL_DEVICE_ID=str(slot % 2))
                p = subprocess.Popen(cmd, cwd=str(CODE), stdout=log, stderr=subprocess.STDOUT, env=env)
                os.utime(logpath, None)
                active[slot] = (p, name, k, logpath)
                print(time.strftime("%H:%M:%S"), "launched", name, "shard", k, "on", port, flush=True)
        time.sleep(5)
    print("sweep finished", flush=True)


if __name__ == "__main__":
    main()
