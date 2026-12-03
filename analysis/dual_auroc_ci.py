"""Uncertainty and a length control for the duality failure signal (Section V-G).

For every CCF test episode, the score is the fraction of executed steps outside gripper windows
whose translational trust region is active (multiplier > 1e-6), as in fig_dual.py. This script adds
  * a bootstrap 95% interval for the AUROC of that score for predicting failure (episodes resampled
    with replacement, stratified by outcome), and
  * the same AUROC when the score is computed only from the first `--early` executed steps, which
    removes the advantage that failing episodes have from running until the step limit.

Usage: python analysis/dual_auroc_ci.py RESULTS_DIR --runs main/ccf_d0_n0.0,main/ccf_d2_n0.0,main/ccf_d4_n0.0
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle

import numpy as np
from scipy.stats import mannwhitneyu

ap = argparse.ArgumentParser()
ap.add_argument("res_dir")
ap.add_argument("--runs", required=True)
ap.add_argument("--C", type=int, default=5)
ap.add_argument("--w_g", type=int, default=5)
ap.add_argument("--early", type=int, default=80, help="steps used for the early-window score (80 = 4 s)")
ap.add_argument("--boot", type=int, default=5000)
ap.add_argument("--out", default=None)
args = ap.parse_args()


def active_outside(ep):
    """Boolean per executed step: trust region active and step outside every gripper window."""
    T = len(ep["executed"])
    nu = np.zeros(T)
    for j, info in enumerate(ep["infos"]):
        t0 = info["t"]
        t1 = ep["infos"][j + 1]["t"] if j + 1 < len(ep["infos"]) else T
        for t in range(t0, min(t1, T)):
            k = t - t0
            if "mult_tr" in info and k < len(info["mult_tr"]):
                nu[t] = info["mult_tr"][k]
    g = np.sign(ep["executed"][:, 6])
    gwin = np.zeros(T, bool)
    for c in np.nonzero(g[1:] != g[:-1])[0] + 1:
        gwin[max(0, c - args.w_g): c + args.w_g + 1] = True
    return nu > 1e-6, ~gwin


def auroc(fail, score):
    u = mannwhitneyu(score[fail], score[~fail], alternative="two-sided").statistic
    return u / (fail.sum() * (~fail).sum())


def boot_ci(fail, score, rng):
    pos, neg = np.nonzero(fail)[0], np.nonzero(~fail)[0]
    vals = []
    for _ in range(args.boot):
        idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        vals.append(auroc(fail[idx], score[idx]))
    return np.percentile(vals, [2.5, 97.5])


full, early, fail, delay = [], [], [], []
for run in args.runs.split(","):
    d = int(run.split("_d")[1].split("_")[0])
    for f in sorted(glob.glob(os.path.join(args.res_dir, run, "episodes", "*.pkl"))):
        ep = pickle.load(open(f, "rb"))
        if len(ep["executed"]) < 20:
            continue
        act, out = active_outside(ep)
        full.append(act[out].mean() if out.any() else 0.0)
        e_act, e_out = act[: args.early], out[: args.early]
        early.append(e_act[e_out].mean() if e_out.any() else 0.0)
        fail.append(not ep["success"])
        delay.append(d)
full, early, fail, delay = map(np.asarray, (full, early, fail, delay))
fail = fail.astype(bool)
rng = np.random.default_rng(0)
res = {"episodes": int(len(fail)), "failures": int(fail.sum())}
for name, s in (("full", full), ("early", early)):
    a = auroc(fail, s)
    lo, hi = boot_ci(fail, s, rng)
    res[name] = {"auroc": float(a), "ci": [float(lo), float(hi)],
                 "median_success": float(np.median(s[~fail])), "median_failure": float(np.median(s[fail]))}
m0 = delay == 0
if fail[m0].any():
    lo, hi = boot_ci(fail[m0], full[m0], rng)
    res["full_d0"] = {"auroc": float(auroc(fail[m0], full[m0])), "ci": [float(lo), float(hi)],
                      "failures": int(fail[m0].sum())}
print(json.dumps(res, indent=1))
if args.out:
    json.dump(res, open(args.out, "w"), indent=1)
