"""Overlap experiment: table ../derived/tab_overlap.tex and figure (change of AP by class), from
../s5mars_overlap_runs.csv and stored bootstrap intervals (data/overlap_intervals.json). Planned in ../analysis_plan.md."""
from fig_common import *
from matplotlib.lines import Line2D
from scipy import stats
import json
D = pd.read_csv(os.path.join(HERE, "..", "s5mars_overlap_runs.csv")); B = json.load(open(os.path.join(DATA, "overlap_intervals.json"))); S = [42, 123, 2024, 7, 99]
g = lambda m, l, s, t, c: D[(D.model == m) & (D.training_list == l) & (D.seed == s) & (D.test_images == t)][c].item()
def pairs(m, suf, c):   # per seed: mean over the halves of (clean, seen)
    H = (("h1", "seen2"), ("h2", "seen1")) if m[0] == "Y" else (("h2", "seen1"),)
    return np.array([[np.nanmean([g(m, "clean", s, h + suf, c) for h, _ in H]), np.nanmean([g(m, k, s, h + suf, c) for h, k in H])] for s in (S if m[0] == "Y" else S[:2])])
def ci(d): return d.mean(), stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5, stats.ttest_1samp(d, 0).pvalue
f = lambda x: ("$+" if x >= 0 else "$-") + "%.1f$" % abs(x); o = []
rows = [("Class-mean AP", "", "mask_AP", "class mean"), (r"\quad without \emph{hole}", "", "mask_AP_without_hole", "without hole"), (r"\quad natural classes (six)", "", "mask_AP_six_frequent", "six frequent"),
        (r"\quad \emph{Hole}", "", "mask_AP[hole]", None), (r"\quad \emph{Trace}", "", "mask_AP[trace]", None), None,
        (r"Class-mean AP, images with $\geq10\%$ visible", "_vis", "mask_AP", None), ("Class-mean AP, other images", "_novis", "mask_AP", None), (r"\quad natural classes, $\geq10\%$ visible", "_vis", "mask_AP_six_frequent", None), (r"\quad natural classes, other images", "_novis", "mask_AP_six_frequent", None)]
for r in rows:
    if r is None: o.append(r"\hline"); continue
    y, m = pairs("YOLO11m-seg", r[1], r[2]), pairs("Mask2Former", r[1], r[2]); d, h, p = ci(y[:, 1] - y[:, 0]); e = m[:, 1] - m[:, 0]
    b = lambda k: "(%s, %s)" % tuple(map(f, B[f"{k}|{r[3]}"]["seeds_and_sols"])) if r[3] else "--"
    if r[3]: assert abs(B[f"yolo|{r[3]}"]["diff"] - d) < 1e-4 and abs(B[f"m2f|{r[3]}"]["diff"] - e.mean()) < 1e-4
    o.append(f"{r[0]} & {y[:, 0].mean():.1f} & {y[:, 1].mean():.1f} & {f(d)} ({f(d - h)}, {f(d + h)}) & {b('yolo')} & {m[:, 0].mean():.1f} & {m[:, 1].mean():.1f} & {f(e[0])}, {f(e[1])} & {b('m2f')} \\\\"); print(o[-1], "p=%.4f" % p)
T = [r"\begin{table}[ht]", r"\centering", r"\caption{Effect of training images from the test sols. Mask AP (\%) on the same test images after training on the \emph{clean} list, which shares no sol with them, and on the \emph{seen} lists of the same size and class counts, which contain other images from the test sols. YOLO11m-seg: five seeds, mean of the two test halves. Mask2Former: two seeds, second half only. Differences are in percentage points; for YOLO11m-seg with 95\% $t$ intervals over seeds (paired by seed), for Mask2Former one value per seed. The last column of each block is the 95\% bootstrap interval over seeds and test sols together (the plan names class-mean AP and AP without \emph{hole}; the row for the natural classes and the intervals for Mask2Former were added later; with two seeds the latter reflect almost only the sols). Intervals for resampled groups of linked sols are given in the text. YOLO11m-seg uses an input of 512 pixels (longer side) in this experiment.}",
     r"\label{tab:overlap}", r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{lcccccccc}", r"\hline\hline", r" & \multicolumn{4}{c}{YOLO11m-seg} & \multicolumn{4}{c}{Mask2Former} \\", r"Measure & Clean & Seen & Difference & Seeds and sols & Clean & Seen & Difference & Seeds and sols \\", r"\hline", *o, r"\hline\hline", r"\end{tabular}}", r"\end{table}", ""]
os.makedirs(os.path.join(HERE, "..", "derived"), exist_ok=True); open(os.path.join(HERE, "..", "derived", "tab_overlap.tex"), "w", encoding="utf8", newline="\n").write("\n".join(T))
print("table equal to the one in the paper:", "\n".join(T).split() == open(os.path.join(HERE, "..", "reference", "tab_overlap.tex"), encoding="utf8").read().split())
O = ["bedrock", "rock", "soil", "ridge", "sand", "sky", "rover", "trace", "hole"]; N = {"bedrock": 5100, "rock": 1000, "soil": 338, "ridge": 103, "sand": 96, "sky": 64, "rover": 20, "trace": 25, "hole": 15}
fig, ax = plt.subplots(figsize=(5.4, 2.9)); fig.subplots_adjust(left=.13, right=.84, top=.87, bottom=.25); ax.set_axisbelow(True); ax.grid(axis="x", color=GRID, lw=.5); ax.axvline(0, color=INK, lw=.7)
for i, c in enumerate(O):
    y, m = pairs("YOLO11m-seg", "", f"mask_AP[{c}]"), pairs("Mask2Former", "", f"mask_AP[{c}]"); d, h, _ = ci(y[:, 1] - y[:, 0]); e = m[:, 1] - m[:, 0]
    ax.plot([d - h, d + h], [i - .17] * 2, color=COL["YOLO11m-seg"], lw=1.1); ax.plot(d, i - .17, "o", ms=4.6, color=COL["YOLO11m-seg"], zorder=3); ax.plot(e, [i + .17] * 2, "*", ms=7.5, color=COL["Mask2Former"], mec="w", mew=.4, zorder=3)
    ax.text(1.12, i, f"{N[c]:,}", transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5); print(c, "%.1f +- %.1f" % (d, h), e.round(1))
ax.text(1.08, -.95, "instances\nper half", transform=ax.get_yaxis_transform(), ha="center", va="center", fontsize=8.5); ax.set_yticks(range(9), O, style="italic"); ax.set_ylim(8.6, -.6); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False); ax.set_xlabel("Change of mask AP with training images from the test sols (pp)")
fig.legend([Line2D([], [], marker="o", color=COL["YOLO11m-seg"], lw=1.1, ms=4.6), Line2D([], [], marker="*", color=COL["Mask2Former"], ls="none", ms=7.5, mec="w", mew=.4)], ["YOLO11m-seg (mean and 95% CI, five seeds)", "Mask2Former (two seeds)"], loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.49, -.01), handletextpad=.4, columnspacing=1.4)
save(fig, "fig_overlap")
# does the shared ground change the difference between the two models? (second half, seeds 42 and 123)
for c in ("mask_AP", "mask_AP_without_hole", "mask_AP_six_frequent"):
    q = {l: [g("Mask2Former", l, s, "h2", c) - g("YOLO11m-seg", l, s, "h2", c) for s in S[:2]] for l in ("clean", "seen1")}; print("Mask2Former - YOLO on H2:", c, {k: np.round(v, 2).tolist() for k, v in q.items()}, "change", np.round(np.subtract(q["seen1"], q["clean"]), 2).tolist())
