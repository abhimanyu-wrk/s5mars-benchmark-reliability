"""Mean IoU of the thresholded map against the score threshold, with the query-marginal value at the side (mean and range over seeds)."""
from fig_common import *
from matplotlib.lines import Line2D
D = runs(); T = [.05, .1, .2, .3, .4, .5]; C = ["Base", "Base+W", "Base+M", "Base+MW", "Base-full", "Mask2Former"]
fig = plt.figure(figsize=(5, 2.75)); ax = fig.add_axes([.1, .27, .66, .7]); bx = fig.add_axes([.785, .27, .205, .7], sharey=ax)
for k, c in enumerate(C):
    d = D[D.configuration == c]; n = len(d); assert n == 5; v = d[["test_mIoU_tau%.2f" % t for t in T]].values; x = np.array(T) + (k - 2.5) * .0055
    ax.plot(x, v.mean(0), color=COL[c], lw=1.4, zorder=2); ax.vlines(x, v.min(0), v.max(0), color=COL[c], lw=1, zorder=2); ax.plot(x, v.mean(0), **mk(c, zorder=3))
    q = d.test_mIoU_qm; bx.plot([k - .36, k + .36], [q.mean()] * 2, color=COL[c], lw=2, solid_capstyle="butt"); bx.vlines(k, q.min(), q.max(), color=COL[c], lw=1); bx.plot(k, q.mean(), **mk(c, zorder=3))
    print(NAME[c], n, v.mean(0).round(2), "QM %.2f" % q.mean())
for a in (ax, bx): a.set_axisbelow(True); a.grid(axis="y", color=GRID, lw=.5)
ax.set_xticks(T, ["0.05", "0.1", "0.2", "0.3", "0.4", "0.5"]); ax.set_xlim(.025, .525); ax.set_ylim(48, 83); ax.set_xlabel("Score threshold $\\tau$"); ax.set_ylabel("Mean IoU (%)")
bx.set_xlim(-.7, 5.7); bx.set_xticks([]); bx.tick_params(axis="y", length=0, labelleft=False); bx.spines["left"].set_visible(False); bx.set_xlabel("Threshold-free", labelpad=8)
fig.legend([Line2D([], [], **mk(c, ls="-", lw=1.4)) for c in C], [NAME[c] for c in C], loc="lower center", ncol=6, frameon=False, bbox_to_anchor=(.5, -.015), handlelength=1.8, columnspacing=.8, handletextpad=.4)
save(fig, "fig_threshold")
