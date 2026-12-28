"""Shared style for the result figures (fig_*.py). Run the scripts from any folder; they write to out/. Labels, colours and markers are fixed per configuration."""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
from scipy import stats
HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "data"); FIG = os.path.join(HERE, "out"); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "STIXGeneral"], "mathtext.fontset": "stix", "font.size": 9,
                     "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.linewidth": .6,
                     "xtick.major.width": .6, "ytick.major.width": .6, "xtick.major.size": 3, "ytick.major.size": 3, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.facecolor": "w", "lines.solid_capstyle": "round"})
INK, INK2, GRID = "#1a1a1a", "#555555", "#dcdcdc"
NAME = {"Base": "Base", "Base+W": "Base+W", "Base+M": "Base+M", "Base+MW": "Base+MW", "Base+MW'": "Base+MW\u2032", "Mask2Former": "Mask2Former", "YOLO11m-seg": "YOLO11m-seg", "Base+MW, identity initialization": "Base+MW (identity init.)", "Base-full": "Base-full"}
# four hues validated all-pairs (CVD dE 13.0, normal 22.0, contrast >= 3:1); Base neutral gray; the replicate and the identity
# initialization share the hue of Base+MW with open markers
COL = {"Base": "#666666", "Base+W": "#2370cd", "Base+M": "#e8691f", "Base+MW": "#00a886", "Base+MW'": "#00a886", "Mask2Former": "#8a1c5c", "YOLO11m-seg": "#1a1a1a", "Base+MW, identity initialization": "#00a886", "Base-full": "#b8860b"}
MK = {"Base": "o", "Base+W": "s", "Base+M": "^", "Base+MW": "D", "Base+MW'": "D", "Mask2Former": "*", "YOLO11m-seg": "x", "Base+MW, identity initialization": "v", "Base-full": "P"}; OPEN = {"Base+MW'", "Base+MW, identity initialization"}
MS = {"Base": 5, "Base+W": 4.8, "Base+M": 5.6, "Base+MW": 4.6, "Base+MW'": 4.6, "Mask2Former": 8.5, "YOLO11m-seg": 5, "Base+MW, identity initialization": 5.4, "Base-full": 6}
CLS = ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"]


def mk(c, scale=1., **k):
    """marker keywords of a configuration"""
    d = dict(marker=MK[c], ms=MS[c] * scale, color=COL[c], mfc="w" if c in OPEN else COL[c], mec=COL[c] if (c in OPEN or c == "YOLO11m-seg") else "w",
             mew=1.1 if (c in OPEN or c == "YOLO11m-seg") else .5, ls="none"); d.update(k); return d


def letter(ax, s, x=0., y=1.02, **k):
    ax.text(x, y, s, transform=ax.transAxes, ha="left", va="bottom", fontsize=9.5, weight="bold", color=INK, **k)


def save(fig, n):
    fig.savefig(os.path.join(FIG, n + ".pdf")); fig.savefig(os.path.join(FIG, n + ".png"), dpi=300); plt.close(fig); print("saved", n)


def runs():
    """All S5Mars runs; the columns val, test, nohole, iw and qm are short names of the measures in the figures."""
    d = pd.read_csv(os.path.join(HERE, "..", "s5mars_runs.csv"))
    short = dict(val="val_mask_AP", test="test_mask_AP", nohole="test_mask_AP_without_hole", iw="test_mask_AP_instance_weighted", qm="test_mIoU_qm")
    nat = d[["test_mask_AP[%s]" % c for c in CLS[:6]]].mean(axis=1)      # mean over the six natural classes
    return pd.concat([d, pd.DataFrame({**{k: d[v] for k, v in short.items()}, "nat": nat})], axis=1)


def welch(a, b):
    """difference of means and Welch 95% CI"""
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b); df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    m, h = a.mean() - b.mean(), stats.t.ppf(.975, df) * (va + vb) ** .5
    return m, (m - h, m + h)


def pooled_sd(d, m):
    """seed SD of a measure pooled over the five Mask DINO configurations, with its 95% CI"""
    g = [d.loc[d.configuration == c, m].to_numpy(float) for c in list(NAME)[:5]]; df = sum(map(len, g)) - 5
    s = (sum(((x - x.mean()) ** 2).sum() for x in g) / df) ** .5
    return s, s * (df / stats.chi2.ppf(.975, df)) ** .5, s * (df / stats.chi2.ppf(.025, df)) ** .5
