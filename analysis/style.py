"""Shared figure style (nature-figure skill, Python backend): Arial 7 pt, editable text, restrained palette.

Method colours are fixed across every figure: baselines in a neutral/blue family, the proposed
CCF variants in a rose accent.
"""
from __future__ import annotations

import os
import sys

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib import font_manager

FONT_DIR = os.environ.get("CCF_FONT_DIR", os.path.join(os.path.dirname(__file__), "..", "fonts"))
if os.path.isdir(FONT_DIR):
    for f in os.listdir(FONT_DIR):
        if f.endswith(".ttf"):
            font_manager.fontManager.addfont(os.path.join(FONT_DIR, f))

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 7,
    "axes.titlesize": 7,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 6.5,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "lines.linewidth": 1.1,
    "legend.frameon": False,
    "figure.dpi": 150,
})

# IEEE two-column widths (inches)
COL = 3.5
FULL = 7.16

COLORS = {
    "raw": "#606060",
    "te": "#B4C0E4",
    "lipo": "#7884B4",
    "groove": "#484878",
    "ccf": "#D1495B",
    "ccf_l1": "#F0A0AC",
    "ccf_nofuse": "#E4A0B4",
    "clarabel": "#7884B4",
    "osqp": "#484878",
    "admm": "#D1495B",
    "admm_py": "#F0A0AC",
}
LABELS = {
    "raw": "Raw", "te": "TE", "lipo": "LiPo", "groove": "GROOVE", "ccf": "CCF (ours)", "ccf_l1": "CCF-$\\ell_1$", "ccf_nofuse": "CCF w/o fusion",
}

QA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "qa")
sys.path.insert(0, QA_DIR)


def panel_label(ax, s, x=-0.18, y=1.04):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=8, fontweight="bold", va="bottom", ha="left")


def save(fig, path, multipanel=True):
    """Export SVG/PDF/PNG after the render-time alignment gate (multi-panel figures)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.canvas.draw()
    if multipanel:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig, json_out=f"{path}.alignment.json", overlay_svg=None,
                                           tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=False)
    fig.savefig(f"{path}.pdf", bbox_inches="tight")
    fig.savefig(f"{path}.svg", bbox_inches="tight")
    fig.savefig(f"{path}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
