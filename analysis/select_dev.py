"""Hyperparameter selection on the development set (rule fixed before looking at test data).

Pool the d=0 and d=2 development episodes. A configuration is eligible if its pooled success rate is at
least the pooled success of Raw minus 2.5 percentage points; among eligible configurations choose the
lowest mean (over d=0, d=2) paired translational jerk ratio; ties broken by the rotational ratio.

Usage: python analysis/select_dev.py RESULTS_DIR/dev [RESULTS_DIR/dev2 ...]
"""
from __future__ import annotations

import sys

import pandas as pd

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from summarize import load, table  # noqa: E402

frames = [load(p) for p in sys.argv[1:]]
df = pd.concat(frames, ignore_index=True)
# runs from different roots may share a name (e.g. raw); keep each root's raw as reference for its own runs
t = table(df)
pooled = df.groupby("config").success.agg(["mean", "count"]).rename(columns={"mean": "succ_pooled", "count": "n"})
jr = t.groupby("config")[["ratio_tr", "ratio_rot"]].mean()
s = pooled.join(jr)
raw_succ = s.loc["raw", "succ_pooled"]
s["eligible"] = s.succ_pooled >= raw_succ - 0.025
s = s.sort_values(["eligible", "ratio_tr", "ratio_rot"], ascending=[False, True, True])
pd.set_option("display.width", 200)
print(s.to_string(float_format=lambda x: f"{x:.3f}"))
best = s[s.eligible & (s.index != "raw")].index[0]
print("\nraw pooled success: %.3f  -> selected: %s" % (raw_succ, best))
