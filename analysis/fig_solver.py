"""Figure 2: solver-level evidence (convergence under penalty rules, run time versus horizon).

Usage: python analysis/fig_solver.py RESULTS_DIR FIG_DIR
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
from style import COL, COLORS, FULL, panel_label, save  # noqa: E402

res_dir, fig_dir = sys.argv[1], sys.argv[2]
bench = json.load(open(os.path.join(res_dir, "solver", "bench_solver.json")))

fig, axes = plt.subplots(1, 3, figsize=(FULL, 2.0), gridspec_kw={"wspace": 0.45})

# (a) iterations to tolerance for four penalty rules (100 random instances per horizon)
ax = axes[0]
rho = json.load(open(os.path.join(res_dir, "solver", "rho_study.json")))
strategies = [("rho=1, fixed", r"$\rho{=}1$" + "\nfixed"), ("rho=1, adaptive", r"$\rho{=}1$" + "\nadapt."),
              ("rho*, fixed", r"$\rho^\star$" + "\nfixed"), ("rho*, adaptive", r"$\rho^\star$" + "\nadapt.")]
rng = np.random.default_rng(0)
for j, (H, c) in enumerate([(10, "#7884B4"), (50, "#D1495B")]):
    for i, (key, _) in enumerate(strategies):
        its = np.array(rho[f"H{H}|{key}"])
        x = i + (j - 0.5) * 0.34
        ax.scatter(x + rng.uniform(-0.07, 0.07, len(its)), its, s=2, color=c, alpha=0.35, lw=0, rasterized=True)
        ax.plot([x - 0.12, x + 0.12], [np.median(its)] * 2, color=c, lw=1.6)
ax.set_yscale("log")
ax.set_xticks(range(4))
ax.set_xticklabels([s for _, s in strategies])
ax.set_ylabel("ADMM iterations to tolerance")
ax.plot([], [], color="#7884B4", lw=1.6, label="$n=10$")
ax.plot([], [], color="#D1495B", lw=1.6, label="$n=50$")
ax.legend(loc="upper right", handlelength=1.2)
ax.set_ylim(30, 3e4)
panel_label(ax, "a")

# (b) solve time versus horizon (median over random instances)
ax = axes[1]
rows = bench["timing"]
Hs = sorted({r["H"] for r in rows})


def med(key):
    return np.array([np.median([r[key] for r in rows if r["H"] == H and r.get(key) is not None]) if any(
        r.get(key) is not None for r in rows if r["H"] == H) else np.nan for H in Hs])


for key, name, c, mk in [("fast_time", "Banded ADMM, compiled", COLORS["admm"], "o"),
                         ("slow_time", "Banded ADMM, NumPy", COLORS["admm_py"], "o"),
                         ("clarabel_solver_time", "Clarabel", COLORS["clarabel"], "s"),
                         ("osqp_solver_time", "OSQP (box variant)", COLORS["osqp"], "^")]:
    y = med(key) * 1e3
    ok = np.isfinite(y)
    ax.loglog(np.array(Hs)[ok], y[ok], marker=mk, ms=3, color=c, label=name)
ax.axvline(10, ymax=0.42, color="#A8A8A8", lw=0.6, ls=":", zorder=0)
ax.axvline(50, ymax=0.42, color="#A8A8A8", lw=0.6, ls=":", zorder=0)
ax.text(10 * 1.1, 0.13, r"$\pi_{0.5}$", fontsize=7.5, color="#606060", ha="left", va="bottom")
ax.text(50 * 1.1, 0.13, "ACT", fontsize=7.5, color="#606060", ha="left", va="bottom")
ax.set_xlabel("Horizon $n$ (steps)")
ax.set_ylabel("Median solve time (ms)")
ax.set_ylim(0.1, 1e5)
handles, labels = ax.get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.66, 0.99), ncol=4, handlelength=1.6,
           columnspacing=1.2, fontsize=6.5)
panel_label(ax, "b")

# (c) iterations versus horizon
ax = axes[2]
it = med("fast_iters")
ax.loglog(Hs, it, marker="o", ms=3, color=COLORS["admm"])
ax.set_xlabel("Horizon $n$ (steps)")
ax.set_ylabel("Median ADMM iterations")
panel_label(ax, "c")

fig.canvas.draw()
save(fig, os.path.join(fig_dir, "fig_solver"))
print("ok")
