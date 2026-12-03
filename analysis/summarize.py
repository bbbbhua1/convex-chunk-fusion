"""Aggregate closed-loop runs: success rate (Wilson 95% CI), jerk (paired geometric-mean ratio vs Raw
with bootstrap CI), command second difference at switches / inside chunks, solver statistics.

Usage: python analysis/summarize.py RESULTS_SUBDIR [--min_eps N] [--csv OUT]
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def load(root):
    rows = []
    for run in sorted(glob.glob(os.path.join(root, "*"))):
        for f in glob.glob(os.path.join(run, "summary_*.jsonl")):
            for ln in open(f):
                r = json.loads(ln)
                r["run"] = os.path.basename(run)
                rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df["config"] = df["run"].str.replace(r"_d\d+_n[\d.]+$", "", regex=True)
        df = df.drop_duplicates(["run", "suite", "task", "episode"], keep="last")
    return df


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def paired_ratio(df, run, ref_run, col, B=2000, seed=0):
    """Geometric mean of per-episode ratios col(run)/col(ref) over matched episodes, bootstrap CI."""
    key = ["suite", "task", "episode"]
    a = df[df.run == run].set_index(key)[col]
    b = df[df.run == ref_run].set_index(key)[col]
    j = a.to_frame("a").join(b.to_frame("b"), how="inner").dropna()
    j = j[(j.a > 0) & (j.b > 0)]
    if len(j) == 0:
        return np.nan, np.nan, np.nan, 0
    lr = np.log(j.a.values / j.b.values)
    rng = np.random.default_rng(seed)
    boots = [np.exp(rng.choice(lr, len(lr)).mean()) for _ in range(B)]
    return float(np.exp(lr.mean())), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(j)


def mcnemar(df, run, ref_run):
    """Exact two-sided McNemar test on matched episodes: (raw ok, method fail) vs (raw fail, method ok)."""
    from scipy.stats import binomtest
    key = ["suite", "task", "episode"]
    a = df[df.run == run].set_index(key).success
    b = df[df.run == ref_run].set_index(key).success
    j = a.to_frame("m").join(b.to_frame("r"), how="inner")
    lose = int(((j.r) & (~j.m)).sum())
    win = int(((~j.r) & (j.m)).sum())
    p = binomtest(win, win + lose, 0.5).pvalue if win + lose > 0 else 1.0
    return lose, win, float(p)


def table(df, min_eps=0):
    out = []
    for run, g in df.groupby("run"):
        if len(g) < min_eps:
            continue
        d = int(g.delay.iloc[0])
        noise = float(g.noise.iloc[0])
        ref = f"raw_d{d}_n{noise}"
        k, n = int(g.success.sum()), len(g)
        lo, hi = wilson(k, n)
        rt = paired_ratio(df, run, ref, "jerk_tr_mean")
        rr = paired_ratio(df, run, ref, "jerk_rot_mean")
        lose, win, pm = mcnemar(df, run, ref) if run != ref else (0, 0, 1.0)
        out.append(dict(run=run, config=g.config.iloc[0], delay=d, noise=noise, n=n, success=k / n, succ_lo=lo,
                        succ_hi=hi, jerk_tr=g.jerk_tr_mean.mean(), jerk_rot=g.jerk_rot_mean.mean(),
                        ratio_tr=rt[0], ratio_tr_lo=rt[1], ratio_tr_hi=rt[2], ratio_rot=rr[0], ratio_rot_lo=rr[1],
                        ratio_rot_hi=rr[2], lose_vs_raw=lose, win_vs_raw=win, mcnemar_p=pm,
                        d2_switch=g.cmd_d2_switch.mean(), d2_inner=g.cmd_d2_inner.mean(),
                        steps=g.steps.mean(), solve_ms=1e3 * g.solve_time_mean.mean(),
                        solve_ms_max=1e3 * g.solve_time_max.max(), iters=g.iters_mean.mean()))
    return pd.DataFrame(out).sort_values(["noise", "delay", "config"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--min_eps", type=int, default=0)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    df = load(a.root)
    t = table(df, a.min_eps)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 200)
    cols = ["run", "n", "success", "lose_vs_raw", "win_vs_raw", "mcnemar_p", "ratio_tr", "ratio_tr_lo", "ratio_tr_hi",
            "ratio_rot", "d2_switch", "d2_inner", "steps", "solve_ms", "iters"]
    print(t[cols].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    if a.csv:
        t.to_csv(a.csv, index=False)
