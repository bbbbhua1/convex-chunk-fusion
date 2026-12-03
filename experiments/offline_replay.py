"""Open-loop replay of fusion methods on recorded pi0.5 chunk streams.

For every recorded episode of a Raw run we keep the stream of chunks (and their activation times),
feed it to each method exactly as the closed-loop client would, and measure on the produced command
sequence: (i) command jerk ||D2 v|| (all steps and at switches), (ii) the cumulative path deviation
||sum (v_method - v_raw)|| from what the policy commanded, and (iii) solver iterations/time.
Because the stream is fixed, this isolates the optimisation trade-off from closed-loop feedback.

Usage: python -m experiments.offline_replay RUN_DIR OUT_JSON [--max_eps 200]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ccf.methods import make_method  # noqa: E402


def replay(ep, method, C=5):
    """Return produced commands (T, 7) and per-activation infos for one recorded episode."""
    T = len(ep["executed"])
    acts = ep["infos"]
    q_times = [i * C for i in range(len(ep["chunks"]))]
    method.reset()
    out = np.zeros((T, 7))
    plan, plan_t0, prev_R, prev_tq = None, 0, None, 0
    infos = []
    for j, a in enumerate(acts):
        t, tq = a["t"], a["tq"]
        if t >= T:
            break
        R = ep["chunks"][q_times.index(tq)]
        chunk = R[t - tq:]
        if plan is not None:
            pp, pr = plan[t - plan_t0:], prev_R[t - prev_tq:]
            m = min(len(pp), len(pr), len(chunk))
            pp, pr = pp[:m], pr[:m]
        else:
            pp = pr = np.zeros((0, 7))
        t0 = time.perf_counter()
        plan, info = method.process(chunk, pp, pr, out[:t])
        info = dict(info)
        info["wall"] = time.perf_counter() - t0
        infos.append(info)
        plan_t0, prev_R, prev_tq = t, R, tq
        t1 = acts[j + 1]["t"] if j + 1 < len(acts) else T
        out[t:min(t1, T)] = plan[: min(t1, T) - t]
    return out, infos


def metrics(v, v_raw, switches):
    """Command jerk, and the per-plan path deviation from the active raw chunk (reset at switches)."""
    d2 = np.linalg.norm(np.diff(v[:, :3], n=2, axis=0), axis=1)
    sw = sorted({i for s in switches for i in (s - 2, s - 1) if 0 <= i < len(d2)})
    bounds = [0] + list(switches) + [len(v)]
    dev = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        if b > a:
            dev.append(np.linalg.norm(np.cumsum(v[a:b, :3] - v_raw[a:b, :3], axis=0), axis=1))
    dev = np.concatenate(dev)
    return {"jerk_all": float(d2.mean()), "jerk_switch": float(d2[sw].mean()) if sw else np.nan,
            "dev_mean": float(dev.mean()), "dev_p95": float(np.percentile(dev, 95)), "dev_max": float(dev.max())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("out")
    ap.add_argument("--max_eps", type=int, default=200)
    ap.add_argument("--mode", default="sweep", choices=["sweep", "frontier"])
    args = ap.parse_args()
    files = sorted(glob.glob(os.path.join(args.run_dir, "episodes", "*.pkl")))[: args.max_eps]
    eps = [pickle.load(open(f, "rb")) for f in files]
    configs = [("raw", "raw", {}), ("te", "te", {}), ("lipo", "lipo", {}), ("groove", "groove", {})]
    if args.mode == "frontier":
        # identical objective (pure jerk), fusion (ramp) and gripper handling; only the trust-region shape differs
        for norm in ("l2", "linf"):
            for sc in (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0):
                configs.append((f"shape_{norm}_s{sc:g}", "ccf", {"lam": 1.0, "w_fid": 0.0, "fusion": "ramp", "norm": norm,
                                                             "r_tr": 0.06 * sc, "r_rot": 0.06 * sc, "r_overlap": 0.4 * sc}))
    sel = {"lam": 100, "r_tr": 0.3, "r_rot": 0.3, "kappa": 0, "fusion": "ramp"}   # CCF selected on the dev set
    if args.mode == "frontier":
        configs.append(("ccf_selected", "ccf", dict(sel)))
    if args.mode == "sweep":
        for lam in (1, 3, 10, 30, 100, 300):                                         # regularization path
            configs.append((f"ccf_lam{lam:g}", "ccf", dict(sel, lam=lam)))
        configs.append(("ccf_nofuse", "ccf", dict(sel, fusion="avg")))
        configs.append(("ccf_cold", "ccf", dict(sel, warm_start=False)))
        configs.append(("ccf_warm_full", "ccf", dict(sel, warm_start=True)))
        configs.append(("ccf_warm_primal", "ccf", dict(sel, warm_start="primal")))
    results = {}
    for label, name, kw in configs:
        m = make_method(name, **kw)
        rows, iters, walls = [], [], []
        for ep in eps:
            if len(ep["executed"]) < 10:
                continue
            v_raw, _ = replay(ep, make_method("raw"))
            v, infos = replay(ep, m)
            rows.append(metrics(v, v_raw, [a["t"] for a in ep["infos"][1:]]))
            iters += [i.get("iters", 0) for i in infos]
            walls += [i["wall"] for i in infos]
        agg = {k: float(np.nanmean([r[k] for r in rows])) for k in rows[0]}
        agg.update(iters_mean=float(np.mean(iters)), iters_median=float(np.median(iters)),
                   wall_ms_mean=1e3 * float(np.mean(walls)), wall_ms_p99=1e3 * float(np.percentile(walls, 99)),
                   n_eps=len(rows), n_solves=len(walls))
        results[label] = agg
        print(label, {k: round(v, 4) for k, v in agg.items()}, flush=True)
    json.dump(results, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
