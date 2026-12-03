"""Figure: development grid of CCF (lambda x radius x kappa), pooled over d = 0 and d = 2.

Claim: smoothing strength trades jerk against success only when overlap fusion (kappa = 1) is combined
with strong smoothing; the selection rule picks the smoothest configuration within 2.5 points of Raw.

Usage: python analysis/fig_dev.py RESULTS_DIR FIG_DIR
"""
from __future__ import annotations

import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib.pyplot as plt  # noqa: E402
from style import COL, COLORS, panel_label, save  # noqa: E402
from summarize import load, table, wilson  # noqa: E402

res_dir, fig_dir = sys.argv[1], sys.argv[2]
df = load(os.path.join(res_dir, "dev"))
t = table(df)
pooled = df.groupby("config").success.agg(["sum", "count"])
jr = t.groupby("config")[["ratio_tr", "ratio_rot"]].mean()
s = pooled.join(jr)
raw = s.loc["raw"]
thr = raw["sum"] / raw["count"] - 0.025

fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True, gridspec_kw={"wspace": 0.12})
lam_col = {1: "#B4C0E4", 10: "#7884B4", 100: "#484878"}
r_size = {0.05: 9, 0.15: 18, 0.3: 30}
selected = "ccf_lam100_r0.3_k0"
for ax, key, xl in zip(axes, ["ratio_tr", "ratio_rot"], ["Translational jerk / Raw", "Rotational jerk / Raw"]):
    for cfg, r in s.iterrows():
        m = re.match(r"ccf_lam(\d+)_r([\d.]+)_k(\d)", cfg)
        if not m:
            continue
        lam, rad, k = int(m.group(1)), float(m.group(2)), int(m.group(3))
        p = r["sum"] / r["count"]
        ax.scatter(r[key], 100 * p, s=r_size[rad], marker="o" if k == 0 else "^", color=lam_col[lam],
                   edgecolor=COLORS["ccf"] if cfg == selected else "none", linewidth=1.0, zorder=3)
    ax.axhline(100 * thr, color="#A8A8A8", lw=0.7, ls="--", zorder=1)
    ax.scatter(1.0, 100 * raw["sum"] / raw["count"], marker="s", s=14, color=COLORS["raw"], zorder=3)
    ax.set_xlabel(xl)
    ax.invert_xaxis()
axes[0].set_ylabel("Pooled success (%)")
axes[0].text(0.985, 100 * thr + 0.12, "eligible above", fontsize=6, color="#808080", ha="left", va="bottom")
panel_label(axes[0], "a", x=-0.3)
panel_label(axes[1], "b", x=-0.08)
# legend proxies
h = [plt.Line2D([], [], marker="o", ls="none", color="#7884B4", ms=4, label=r"$\kappa=0$"),
     plt.Line2D([], [], marker="^", ls="none", color="#7884B4", ms=4, label=r"$\kappa=1$")]
h += [plt.Line2D([], [], marker="o", ls="none", color=c, ms=4, label=fr"$\lambda={l}$") for l, c in lam_col.items()]
h += [plt.Line2D([], [], marker="s", ls="none", color=COLORS["raw"], ms=3.5, label="Raw")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, handletextpad=0.2, columnspacing=0.8)
save(fig, os.path.join(fig_dir, "fig_dev"))
print(s.assign(p=s["sum"] / s["count"]).sort_values("ratio_tr").round(3).to_string())
