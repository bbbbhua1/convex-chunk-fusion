"""Generate the LaTeX tables of the report directly from the result files (no hand-copied numbers).

Usage: python analysis/make_tables.py RESULTS_DIR OUT_DIR
Writes: tab_main.tex, tab_noise.tex, tab_suite.tex, tab_verify.tex (when inputs exist).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load, table, wilson  # noqa: E402

res_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
NAMES = {"raw": "Raw", "te": "TE \\cite{zhao2023act}", "lipo": "LiPo \\cite{son2025lipo}",
         "groove": "GROOVE \\cite{yun2026groove}", "ccf": "CCF (ours)", "ccf_nofuse": "\\quad w/o fusion",
         "ccf_l1": "\\quad $\\ell_1$ variant"}
ORDER = ["raw", "te", "lipo", "groove", "ccf", "ccf_nofuse", "ccf_l1"]


def pct(x):
    """Percentage with one decimal, rounding half up (avoids 94.25 -> 94.2)."""
    return f"{np.floor(1000 * x + 0.5) / 10:.1f}"


def fmt_ratio(r, lo, hi, best=False):
    if not np.isfinite(r):
        return "--"
    s = f"{r:.2f}"
    return f"\\textbf{{{s}}}" if best else s


def main_table(t, delays, path, caption, label):
    lines = [
        "\\begin{table*}[t]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}",
        "\\setlength{\\tabcolsep}{4.5pt}",
        "\\begin{tabular}{l" + "ccc" * len(delays) + "c}", "\\toprule",
        " & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$d={d}$}}" for d in delays) + " & \\\\",
        " ".join(f"\\cmidrule(lr){{{2 + 3 * i}-{4 + 3 * i}}}" for i in range(len(delays))),
        "Method & " + " & ".join(["Succ. (\\%) & $J_{\\mathrm{tr}}$ ratio & $J_{\\mathrm{rot}}$ ratio"] * len(delays))
        + " & Time (ms) \\\\", "\\midrule",
    ]
    for c in ORDER:
        g = t[t.config == c]
        if not len(g):
            continue
        cells = [NAMES[c]]
        for d in delays:
            r = g[g.delay == d]
            if not len(r):
                cells += ["--"] * 3
                continue
            r = r.iloc[0]
            col = t[t.delay == d]
            best_tr = r.ratio_tr <= col.ratio_tr.min() + 1e-12
            best_rot = r.ratio_rot <= col.ratio_rot.min() + 1e-12
            dag = "$^\\dagger$" if (c != "raw" and r.mcnemar_p < 0.05) else ""
            cells.append(f"{pct(r.success)}{dag}")
            cells.append(fmt_ratio(r.ratio_tr, r.ratio_tr_lo, r.ratio_tr_hi, best_tr and c != "raw"))
            cells.append(fmt_ratio(r.ratio_rot, r.ratio_rot_lo, r.ratio_rot_hi, best_rot and c != "raw"))
        tm = g.solve_ms.mean()
        cells.append("--" if c in ("raw", "te") else f"{tm:.2f}")
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
    open(path, "w").write("\n".join(lines) + "\n")


def suite_table(df, d, path):
    g = df[(df.delay == d) & (df.noise == 0.0)]
    suites = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
    short = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "LIBERO-10"}
    lines = ["\\begin{table}[t]", "\\centering",
             f"\\caption{{Success rate (\\%) per LIBERO suite at $d={d}$.}}", "\\label{tab:suite}",
             "\\setlength{\\tabcolsep}{4pt}",
             "\\begin{tabular}{lccccc}", "\\toprule",
             "Method & " + " & ".join(short[s] for s in suites) + " & All \\\\", "\\midrule"]
    for c in ORDER:
        h = g[g.config == c]
        if not len(h):
            continue
        cells = [NAMES[c].split(" \\cite")[0]]
        for s in suites:
            hs = h[h.suite == s]
            cells.append(pct(hs.success.mean()) if len(hs) else "--")
        cells.append(pct(h.success.mean()))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(lines) + "\n")


def verify_table(path_json, path):
    d = json.load(open(path_json))
    df = pd.DataFrame(d["rows"])
    df["variant"] = np.where(df.norm == "l2", "SOC", "Box") + np.where(df.box == "True", ", limits", "") + \
        np.where(df.mu != "0.0", ", $\\ell_1$", "")
    df.loc[df.get("tiny", pd.Series(["nan"] * len(df))).astype(str) == "True", "variant"] += ", tiny radii"
    df.loc[df.get("w_scale", pd.Series(["nan"] * len(df))).astype(str) == "0.0", "variant"] += ", $w=0$"
    lines = ["\\begin{table}[t]", "\\centering",
             "\\caption{Banded ADMM versus Clarabel on random CCF instances (tolerance $10^{-8}$, 25 instances per row, "
             "$n\\in\\{5,10,25,50,100\\}$). Worst case over the row.}", "\\label{tab:verify}",
             "\\setlength{\\tabcolsep}{3pt}",
             "\\begin{tabular}{lccc}", "\\toprule",
             "Trust region, extras & Rel. obj. gap & $\\max|P-P_{\\mathrm{ref}}|$ & KKT res. \\\\", "\\midrule"]
    for v, g in df.groupby("variant", sort=False):
        kkt = np.maximum.reduce([g.tr_violation, g.box_violation, g.stationarity]).max()
        lines.append(f"{v} & {g.rel_obj_gap.max():.1e} & {g.max_abs_diff.max():.1e} & {kkt:.1e} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    vj = os.path.join(res_dir, "solver", "test_solver_results.json")
    if os.path.exists(vj):
        verify_table(vj, os.path.join(out_dir, "tab_verify.tex"))
    main_dir = os.path.join(res_dir, "main")
    if os.path.isdir(main_dir):
        df = load(main_dir)
        t = table(df[df.noise == 0.0])
        delays = sorted(t.delay.unique())
        main_table(t, delays, os.path.join(out_dir, "tab_main.tex"),
                   "Closed-loop results of $\\pi_{0.5}$ on LIBERO under inference delay $d$. Jerk ratios are paired "
                   "geometric means over 400 matched episodes relative to Raw (lower is smoother); time is the mean "
                   "post-processing time per chunk over all delays. Bold: smoothest method per column. $^\\dagger$: unadjusted exact "
                   "McNemar $p<0.05$ against Raw at the same delay; neither difference remains significant after a Holm "
                   "correction over the 18 comparisons with Raw.", "tab:main")
        suite_table(df, 0, os.path.join(out_dir, "tab_suite.tex"))
        tn = table(df[(df.noise > 0) | ((df.noise == 0) & (df.delay == 0))])
        tn = tn[tn.delay == 0]
        if (tn.noise > 0).any():
            noises = sorted(tn.noise.unique())
            lines = ["\\begin{table}[t]", "\\centering",
                     "\\caption{Gaussian noise of standard deviation $\\sigma$ added to every raw chunk ($d=0$, 400 episodes per cell): "
                     "success rate (\\%) and mean translational EE jerk ($\\mathrm{m/s^3}$).}",
                     "\\label{tab:noise}", "\\setlength{\\tabcolsep}{3.5pt}",
                     "\\begin{tabular}{l" + "cc" * len(noises) + "}", "\\toprule",
                     " & " + " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\sigma={s:g}$}}" for s in noises) + " \\\\",
                     "Method & " + " & ".join(["Succ. & $J_{\\mathrm{tr}}$"] * len(noises)) + " \\\\", "\\midrule"]
            for c in ORDER:
                g = tn[tn.config == c]
                if not (g.noise > 0).any():  # only methods evaluated under noise
                    continue
                cells = [NAMES[c].split(" \\cite")[0]]
                for s in noises:
                    r = g[g.noise == s]
                    if len(r):
                        r = r.iloc[0]
                        cells += [pct(r.success), f"{r.jerk_tr:.2f}"]
                    else:
                        cells += ["--", "--"]
                lines.append(" & ".join(cells) + " \\\\")
            lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
            open(os.path.join(out_dir, "tab_noise.tex"), "w").write("\n".join(lines) + "\n")
    print("tables written to", out_dir)
