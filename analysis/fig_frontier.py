"""Figure 5: smoothness/fidelity trade-off on recorded pi0.5 chunk streams (open-loop replay, 400 test episodes).

(a) mean command jerk vs mean per-plan path deviation; (b) jerk at chunk switches vs 95th-percentile deviation.
Curves: trust-region shape families (ball = SOC vs box; same pure-jerk objective, ramp fusion and gripper
handling, scale swept) and the regularization path of the selected CCF in lambda. Points: baselines.

Usage: python analysis/fig_frontier.py RESULTS_DIR FIG_DIR --frontier replay/frontier_d0.json --sweep replay/sweep_d0.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
from style import COLORS, FULL, LABELS, panel_label, save  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("res_dir")
ap.add_argument("fig_dir")
ap.add_argument("--frontier", required=True)
ap.add_argument("--sweep", required=True)
ap.add_argument("--name", default="fig_frontier")
args = ap.parse_args()
F = json.load(open(os.path.join(args.res_dir, args.frontier)))
S = json.load(open(os.path.join(args.res_dir, args.sweep)))

fig, axes = plt.subplots(1, 2, figsize=(FULL * 0.78, 2.05), gridspec_kw={"wspace": 0.38})
for ax, (xk, yk, xl, yl) in zip(axes, [("dev_mean", "jerk_all", "Mean path deviation (normalized)",
                                        r"Mean command jerk $\|\Delta^2 v\|$"),
                                       ("dev_p95", "jerk_switch", "95th-percentile path deviation",
                                        r"$\|\Delta^2 v\|$ at chunk switches")]):
    for norm, c, ls, lab in (("l2", COLORS["ccf"], "-", "Ball (SOC), scale swept"),
                             ("linf", COLORS["lipo"], "--", "Box, scale swept")):
        keys = sorted([k for k in F if k.startswith(f"shape_{norm}_s")], key=lambda k: float(k.split("_s")[-1]))
        ax.plot([F[k][xk] for k in keys], [F[k][yk] for k in keys], ls=ls, marker="o", ms=2, color=c, lw=1.0,
                label=lab)
    lam_keys = sorted([k for k in S if k.startswith("ccf_lam")], key=lambda k: float(k[7:]))
    ax.plot([S[k][xk] for k in lam_keys], [S[k][yk] for k in lam_keys], ls=":", marker="v", ms=2.4,
            color="#A0303C", lw=1.0, label=r"CCF, $\lambda$ path (1 to 300)")
    pts = [("raw", "s", COLORS["raw"], "Raw"), ("te", "D", COLORS["te"], "TE"), ("lipo", "D", COLORS["lipo"], "LiPo"),
           ("groove", "D", COLORS["groove"], "GROOVE"), ("ccf_nofuse", "o", COLORS["ccf_nofuse"], "CCF w/o fusion"),
           ("ccf_lam100", "*", COLORS["ccf"], "CCF (selected)")]
    for key, mk, c, lab in pts:
        if key in S:
            ax.plot(S[key][xk], S[key][yk], marker=mk, ms=8 if mk == "*" else 3.4, ls="none", color=c,
                    mec="white" if mk != "*" else "k", mew=0.4, label=lab, zorder=6 if mk == "*" else 4)
    ax.set_yscale("log")
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
panel_label(axes[0], "a", x=-0.22)
panel_label(axes[1], "b", x=-0.22)
h, lab = axes[0].get_legend_handles_labels()
fig.legend(h, lab, loc="center left", bbox_to_anchor=(0.99, 0.5), handlelength=1.6, labelspacing=0.5)
save(fig, os.path.join(args.fig_dir, args.name))
print("ok")
