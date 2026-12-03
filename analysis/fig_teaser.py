"""Figure 1: why chunk switches are jerky, what CCF constrains, and the resulting trade-off.

(a) A pi0.5 rollout on LIBERO with inference delay d = 2: every queried chunk (thin), the command
    Raw would execute (dashed, a jump at every switch) and the CCF plan (red).
(b) Trust-region geometry in a 2-D slice: LiPo's box, GROOVE's family of rotated boxes, CCF's ball.
(c) Success versus translational jerk ratio for all methods at d = 2 (main test set).

Usage: python analysis/fig_teaser.py RESULTS_DIR FIG_DIR --run main/ccf_d2_n0.0 --table main_table.csv
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402
from style import COLORS, FULL, LABELS, panel_label, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("res_dir")
ap.add_argument("fig_dir")
ap.add_argument("--run", required=True)
ap.add_argument("--episode", default=None)
ap.add_argument("--table", default=None, help="CSV written by fig_closed_loop.py")
ap.add_argument("--window", type=float, nargs=2, default=None, help="time window (s) for panel a")
ap.add_argument("--C", type=int, default=5)
ap.add_argument("--delay", type=int, default=2)
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.res_dir, args.run, "episodes", "*.pkl")))
f = os.path.join(args.res_dir, args.run, "episodes", args.episode + ".pkl") if args.episode else files[0]
ep = pickle.load(open(f, "rb"))
ex = ep["executed"]
T = len(ex)
acts = ep["infos"]
q_times = [i * args.C for i in range(len(ep["chunks"]))]

# Raw counterfactual: what the policy chunk would have commanded at each executed step
raw = np.full((T, 7), np.nan)
for j, info in enumerate(acts):
    t0, tq = info["t"], info["tq"]
    t1 = acts[j + 1]["t"] if j + 1 < len(acts) else T
    R = ep["chunks"][q_times.index(tq)]
    for t in range(t0, min(t1, T)):
        raw[t] = R[t - tq]

# choose the window with the largest raw jump at a switch (unless given)
dim = int(np.argmax(np.nanstd(raw[:, :3], axis=0)))
if args.window:
    w0, w1 = args.window
else:
    jumps = [(abs(raw[i["t"], dim] - ex[i["t"] - 1, dim]), i["t"]) for i in acts[1:] if 0 < i["t"] < T]
    tj = max(jumps)[1]
    w0, w1 = max(0, (tj - 12) * 0.05), min(T, tj + 12) * 0.05
dt = 0.05

fig = plt.figure(figsize=(FULL, 2.0))
gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 1, 1.05], wspace=0.62)
ax = fig.add_subplot(gs[0])
for i, (R, tq) in enumerate(zip(ep["chunks"], q_times)):
    tt = (tq + np.arange(len(R))) * dt
    keep = (tt >= w0) & (tt <= w1)
    if not keep.any():
        continue
    ax.plot(tt[keep], R[keep, dim], color="#B4C0E4", lw=0.7, zorder=1)
    if keep[0]:
        ax.plot(tt[0], R[0, dim], "o", ms=1.8, color="#B4C0E4", zorder=1)
tt = np.arange(T) * dt
win = (tt >= w0 - dt) & (tt <= w1 + dt)
ax.step(tt[win], raw[win, dim], where="post", color=COLORS["raw"], lw=0.9, ls="--", label="Raw", zorder=2)
ax.step(tt[win], ex[win, dim], where="post", color=COLORS["ccf"], lw=1.4, label="CCF", zorder=3)
for i in acts[1:]:
    if w0 <= i["t"] * dt <= w1:
        ax.axvline(i["t"] * dt, color="#D8D8D8", lw=0.6, zorder=0)
ax.plot([], [], color="#B4C0E4", lw=0.7, label="Policy chunks")
ax.set_xlim(w0, w1)
ax.set_xlabel("Time (s)")
ax.set_ylabel(f"Command ${'xyz'[dim]}$ (normalized)")
ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3, handlelength=1.5, columnspacing=1.0,
          borderaxespad=0.2)
panel_label(ax, "a", x=-0.16, y=1.14)

# (b) geometry of the trust regions (2-D slice)
ax = fig.add_subplot(gs[1])
eps0, tight = 0.15, 0.05
wide = np.sqrt(eps0 ** 3 / tight)
for i, ang in enumerate((0, 45, 90, 135)):  # four of GROOVE's directional boxes visible in this slice
    th = np.deg2rad(ang)
    Q = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    corners = np.array([[tight, wide], [-tight, wide], [-tight, -wide], [tight, -wide]]) @ Q.T
    ax.add_patch(Polygon(corners, closed=True, fill=False, ec=COLORS["groove"], lw=0.7, ls=(0, (2, 1.5)),
                         label="GROOVE: rotated boxes" if i == 0 else None))
ax.add_patch(Rectangle((-eps0, -eps0), 2 * eps0, 2 * eps0, fill=False, ec=COLORS["lipo"], lw=1.0,
                       label="LiPo: box"))
ax.add_patch(Circle((0, 0), eps0, fill=True, fc="#F0C0CC", ec=COLORS["ccf"], lw=1.3, alpha=0.85,
                    label="CCF: ball (SOC)"))
ax.set_xlim(-0.3, 0.3)
ax.set_ylim(-0.3, 0.3)
ax.set_aspect("equal")
ax.set_xticks([-0.2, 0, 0.2])
ax.set_yticks([-0.2, 0, 0.2])
ax.set_xlabel(r"Deviation $e_x$")
ax.set_ylabel(r"Deviation $e_y$")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, handlelength=1.4, labelspacing=0.25,
          borderaxespad=0.2)
panel_label(ax, "b", x=-0.42, y=1.14)

# (c) jerk reduction with success unchanged, d = 2 (main methods)
ax = fig.add_subplot(gs[2])
order = ["te", "groove", "lipo", "ccf"]
if args.table and os.path.exists(args.table):
    t = pd.read_csv(args.table).set_index(["config", "delay", "noise"])
    raw_s = t.loc[("raw", args.delay, 0.0)].success
    for i, c in enumerate(order):
        r = t.loc[(c, args.delay, 0.0)]
        ax.errorbar(r.ratio_tr, i, xerr=[[r.ratio_tr - r.ratio_tr_lo], [r.ratio_tr_hi - r.ratio_tr]], fmt="o",
                    ms=4.5 if c == "ccf" else 3.5, color=COLORS[c], elinewidth=0.8, capsize=0)
        ax.text(1.04, i, f"{100 * r.success:.1f}", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=6.5, color=COLORS[c] if c != "te" else "#7884B4")
    ax.text(1.04, len(order) - 0.35, f"Success (%)\nRaw: {100 * raw_s:.1f}", transform=ax.get_yaxis_transform(),
            va="bottom", ha="left", fontsize=6.5, color="#606060")
ax.set_yticks(range(len(order)))
ax.set_yticklabels([LABELS[c] for c in order])
ax.set_ylim(-0.6, len(order) - 0.4)
ax.axvline(1.0, color="#A8A8A8", lw=0.6, ls=":")
ax.set_xlim(1.03, 0.5)
ax.set_xlabel(f"Translational jerk / Raw ($d={args.delay}$)")
panel_label(ax, "c", x=-0.62, y=1.14)

save(fig, os.path.join(args.fig_dir, "fig_teaser"), multipanel=False)
print("episode", os.path.basename(f), "window", w0, w1, "dim", dim)
