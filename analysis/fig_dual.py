"""Figure 4: the trust-region multipliers of CCF price the conflict between smoothness and the policy.

Panels: (a) one LIBERO-10 rollout: policy (raw-chunk) commands versus the executed CCF commands;
(b) the translational multiplier nu_k of the executed step, with chunk switches and gripper windows;
(c) nu at the first planned step versus the size of the policy's jump at the switch (all episodes);
(d) mean nu by position inside the executed part of each plan (outside gripper windows).

Usage: python analysis/fig_dual.py RESULTS_DIR FIG_DIR --run main/ccf_d2_n0.0 [--episode libero_10_t03_e02]
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from style import COLORS, FULL, panel_label, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("res_dir")
ap.add_argument("fig_dir")
ap.add_argument("--run", required=True, help="run used for the example episode")
ap.add_argument("--agg_runs", default=None, help="comma-separated runs pooled for panels c-d (default: --run)")
ap.add_argument("--episode", default=None)
ap.add_argument("--C", type=int, default=5)
ap.add_argument("--w_g", type=int, default=5)
args = ap.parse_args()

files = sorted(glob.glob(os.path.join(args.res_dir, args.run, "episodes", "*.pkl")))
assert files, "no trajectories"
agg_files = []
for r in (args.agg_runs.split(",") if args.agg_runs else [args.run]):
    agg_files += sorted(glob.glob(os.path.join(args.res_dir, r, "episodes", "*.pkl")))


def per_step(ep):
    """Per executed step: policy command (active raw chunk), executed command, multiplier, flags."""
    T = len(ep["executed"])
    raw = np.full((T, 7), np.nan)
    nu_tr = np.full(T, np.nan)
    nu_rot = np.full(T, np.nan)
    pos_in_plan = np.full(T, -1)
    acts = ep["infos"]
    # chunks are stored in query order (one query every C steps); activation j uses the query at tq
    q_times = [i * args.C for i in range(len(ep["chunks"]))]
    for j, info in enumerate(acts):
        t0, tq = info["t"], info["tq"]
        t1 = acts[j + 1]["t"] if j + 1 < len(acts) else T
        R = ep["chunks"][q_times.index(tq)]
        for t in range(t0, min(t1, T)):
            k = t - t0
            if "mult_tr" in info and k < len(info["mult_tr"]):
                nu_tr[t] = info["mult_tr"][k]
                nu_rot[t] = info["mult_rot"][k]
            pos_in_plan[t] = k
            if t - tq < len(R):
                raw[t] = R[t - tq]
    g = np.sign(ep["executed"][:, 6])
    change = np.nonzero(g[1:] != g[:-1])[0] + 1
    gwin = np.zeros(T, bool)
    for c in change:
        gwin[max(0, c - args.w_g): c + args.w_g + 1] = True
    return raw, nu_tr, nu_rot, pos_in_plan, gwin


# ------------------------------------------------------------------ aggregate statistics
from scipy.stats import mannwhitneyu  # noqa: E402


def roc_auc_score(y_true, score):
    """AUROC via the Mann-Whitney U statistic (positives = y_true True)."""
    y_true = np.asarray(y_true, bool)
    u = mannwhitneyu(score[y_true], score[~y_true], alternative="two-sided").statistic
    return u / (y_true.sum() * (~y_true).sum())

OFFS = range(-15, 16)
off_act = {o: [] for o in OFFS}
ep_frac, ep_succ = [], []
n_out = n_out_act = 0
for f in agg_files:
    ep = pickle.load(open(f, "rb"))
    if len(ep["executed"]) < 20:
        continue
    raw, nu_tr, nu_rot, pos, gwin = per_step(ep)
    active = np.nan_to_num(nu_tr) > 1e-6
    g = np.sign(ep["executed"][:, 6])
    ch = np.nonzero(g[1:] != g[:-1])[0] + 1
    for t in range(len(active)):
        if len(ch):
            o = int(t - ch[np.argmin(np.abs(ch - t))])
            if o in off_act:
                off_act[o].append(active[t])
    out = ~gwin
    n_out += out.sum()
    n_out_act += (active & out).sum()
    ep_frac.append(active[out].mean() if out.any() else 0.0)
    ep_succ.append(ep["success"])
ep_frac, ep_succ = np.array(ep_frac), np.array(ep_succ, bool)
auroc = roc_auc_score(~ep_succ, ep_frac) if (~ep_succ).any() else np.nan

# ------------------------------------------------------------------ example episode
if args.episode:
    ex_file = os.path.join(args.res_dir, args.run, "episodes", args.episode + ".pkl")
else:  # longest successful episode
    best = None
    for f in files:
        ep = pickle.load(open(f, "rb"))
        if ep["success"] and (best is None or len(ep["executed"]) > best[0]):
            best = (len(ep["executed"]), f)
    ex_file = best[1]
ep = pickle.load(open(ex_file, "rb"))
raw, nu_tr, nu_rot, pos, gwin = per_step(ep)
ex = ep["executed"]
T = len(ex)
tt = np.arange(T) * 0.05
switches = [i["t"] for i in ep["infos"][1:]]

fig = plt.figure(figsize=(FULL, 3.1))
gs = GridSpec(2, 3, figure=fig, width_ratios=[2.2, 1, 1], hspace=0.45, wspace=0.55)
ax_a = fig.add_subplot(gs[0, 0])
ax_b = fig.add_subplot(gs[1, 0], sharex=ax_a)
ax_c = fig.add_subplot(gs[:, 1])
ax_d = fig.add_subplot(gs[:, 2])

for ax in (ax_a, ax_b):
    for s in switches:
        ax.axvline(s * 0.05, color="#D8D8D8", lw=0.5, zorder=0)
    starts = np.nonzero(np.diff(np.r_[0, gwin.astype(int)]) == 1)[0]
    ends = np.nonzero(np.diff(np.r_[gwin.astype(int), 0]) == -1)[0]
    for a, b in zip(starts, ends):
        ax.axvspan(a * 0.05, (b + 1) * 0.05, color="#E0F0F0", lw=0, zorder=0)

dim = int(np.argmax(np.nanstd(raw[:, :3], axis=0)))
ax_a.plot(tt, raw[:, dim], color=COLORS["raw"], lw=0.8, label="Policy chunk (raw)")
ax_a.plot(tt, ex[:, dim], color=COLORS["ccf"], lw=1.2, label="Executed (CCF)")
ax_a.set_ylabel(f"Command ${'xyz'[dim]}$ (norm.)")
ax_a.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=1.6)
plt.setp(ax_a.get_xticklabels(), visible=False)
panel_label(ax_a, "a", x=-0.09)

ax_b.plot(tt, nu_tr, color=COLORS["ccf"], lw=0.9, label=r"$\nu^{\mathrm{tr}}_k$")
ax_b.set_yscale("symlog", linthresh=1e-3)
ax_b.set_ylabel(r"Multiplier $\nu^{\mathrm{tr}}$")
ax_b.set_xlabel("Time (s)")
ax_b.set_xlim(0, tt[-1])
panel_label(ax_b, "b", x=-0.09)

offs = np.array(list(OFFS))
frac = np.array([np.mean(off_act[o]) if off_act[o] else np.nan for o in OFFS])
ax_c.axvspan(-args.w_g - 0.5, args.w_g + 0.5, color="#E0F0F0", lw=0, zorder=0)
ax_c.plot(offs, 100 * frac, marker="o", ms=2.2, color=COLORS["ccf"], lw=1.1)
ax_c.set_xlabel("Steps from gripper event")
ax_c.set_ylabel("Trust region active (% of steps)")
ax_c.set_ylim(0, 105)
panel_label(ax_c, "c")

rng = np.random.default_rng(0)
for i, (mask, lab, c) in enumerate([(ep_succ, "Success", "#B4C0E4"), (~ep_succ, "Failure", COLORS["ccf"])]):
    y = 100 * ep_frac[mask]
    ax_d.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=3, color=c, alpha=0.5, lw=0, rasterized=True)
    ax_d.plot([i - 0.25, i + 0.25], [np.median(y)] * 2, color="k", lw=1.2)
ax_d.set_xticks([0, 1])
ax_d.set_xticklabels([f"Success\n($n$={ep_succ.sum()})", f"Failure\n($n$={(~ep_succ).sum()})"])
ax_d.set_ylabel("Active steps outside windows (%)")
ax_d.set_xlim(-0.6, 1.6)
ax_d.set_title(f"AUROC = {auroc:.2f}", fontsize=6.5, pad=2)
panel_label(ax_d, "d")

fig.canvas.draw()
save(fig, os.path.join(args.fig_dir, "fig_dual"), multipanel=False)
print("example", os.path.basename(ex_file), "episodes", len(ep_frac), "failures", int((~ep_succ).sum()),
      "active outside %.4f" % (n_out_act / n_out), "AUROC %.3f" % auroc,
      "median frac succ/fail %.4f %.4f" % (np.median(ep_frac[ep_succ]), np.median(ep_frac[~ep_succ])),
      "offsets", {o: round(float(v), 3) for o, v in zip(OFFS, frac)})
