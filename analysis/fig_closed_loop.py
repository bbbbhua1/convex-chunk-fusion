"""Figure 3: closed-loop smoothness and success of all methods versus inference delay.

Claim: CCF reduces EE jerk the most at every delay without lowering success; the advantage of
fusion over the overlap grows with the delay-induced mismatch between consecutive chunks.

Usage: python analysis/fig_closed_loop.py RESULTS_DIR FIG_DIR [--sub main]
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
from style import COLORS, FULL, LABELS, panel_label, save  # noqa: E402
from summarize import load, table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("res_dir")
ap.add_argument("fig_dir")
ap.add_argument("--sub", default="main")
ap.add_argument("--configs", default="raw,te,lipo,groove,ccf")
args = ap.parse_args()

df = load(os.path.join(args.res_dir, args.sub))
df = df[df.noise == 0.0]
t = table(df)
t.to_csv(os.path.join(args.res_dir, args.sub + "_table.csv"), index=False)
configs = [c for c in args.configs.split(",") if c in set(t.config)]
delays = sorted(t.delay.unique())

fig, axes = plt.subplots(1, 4, figsize=(FULL, 1.9), gridspec_kw={"wspace": 0.55})
offs = np.linspace(-0.18, 0.18, len(configs))


def series(ax, col, lo, hi, scale=1.0):
    for o, c in zip(offs, configs):
        g = t[t.config == c].set_index("delay").reindex(delays)
        x = np.array(delays) + o
        y = g[col].values * scale
        ax.plot(x, y, marker="o", ms=2.8, color=COLORS.get(c, "k"), label=LABELS.get(c, c),
                lw=1.4 if c.startswith("ccf") else 0.9, zorder=3 if c.startswith("ccf") else 2)
        if lo is not None:
            ax.vlines(x, g[lo].values * scale, g[hi].values * scale, color=COLORS.get(c, "k"), lw=0.7)
    ax.set_xticks(delays)
    ax.set_xlabel("Inference delay $d$ (steps)")


ax = axes[0]
series(ax, "ratio_tr", "ratio_tr_lo", "ratio_tr_hi")
ax.axhline(1, color="#A8A8A8", lw=0.6, ls=":")
ax.set_ylabel("Translational jerk / Raw")
panel_label(ax, "a")

ax = axes[1]
series(ax, "ratio_rot", "ratio_rot_lo", "ratio_rot_hi")
ax.axhline(1, color="#A8A8A8", lw=0.6, ls=":")
ax.set_ylabel("Rotational jerk / Raw")
panel_label(ax, "b")

ax = axes[2]
series(ax, "d2_switch", None, None)
ax.set_ylabel(r"$\|\Delta^2 v\|$ at chunk switches")
panel_label(ax, "c")

ax = axes[3]
series(ax, "success", "succ_lo", "succ_hi", scale=100)
ax.set_ylabel("Success rate (%)")
panel_label(ax, "d")

handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=len(configs), handlelength=1.6,
           columnspacing=1.4)
save(fig, os.path.join(args.fig_dir, "fig_closed_loop"))
print(t[["run", "n", "success", "ratio_tr", "ratio_rot", "d2_switch"]].to_string(index=False))
