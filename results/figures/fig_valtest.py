"""Validation against test mask AP for every run, with configuration means: (a) mean over all nine classes, (b) mean without the class hole."""
from fig_common import *
from matplotlib.lines import Line2D
D = runs(); C = ["Base", "Base+W", "Base+M", "Base+MW", "Base+MW'", "Base+MW, identity initialization", "Base-full", "Mask2Former", "YOLO11m-seg"]; D = D[D.configuration.isin(C)]
A = {f"{s}{n}": D[[f"{s}_mask_AP[{c}]" for c in CLS[:n]]].mean(axis=1) for s in ("val", "test") for n in (9, 8)}
assert len(D) == 40 and np.allclose(A["val9"], D.val_mask_AP) and np.allclose(A["test9"], D.test_mask_AP)
fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.75)); fig.subplots_adjust(left=.068, right=.992, top=.95, bottom=.245, wspace=.21)
for ax, n, xl, yl in ((axs[0], 9, (50.4, 60.2), (43.4, 50.6)), (axs[1], 8, (51, 62.4), (44.3, 50.3))):
    X, Y = A[f"val{n}"], A[f"test{n}"]; ax.set_axisbelow(True); ax.grid(color=GRID, lw=.5); assert X.between(*xl).all() and Y.between(*yl).all()
    for c in C:
        k = D.configuration == c; op = c in OPEN or c == "YOLO11m-seg"; print(n, NAME[c], k.sum(), "val %.2f test %.2f" % (X[k].mean(), Y[k].mean()))
        ax.plot(X[k], Y[k], **mk(c, .8, alpha=.6, zorder=2)); ax.plot(X[k].mean(), Y[k].mean(), **mk(c, 1.4, mec=COL[c] if op else INK, mew=1.5 if op else .8, zorder=4))
    m = D.configuration.isin(C[:5]); print(n, "classes, Spearman of the 23 Mask DINO runs:", round(X[m].corr(Y[m], method="spearman"), 2))
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks(range(int(xl[0] + .99), int(xl[1]) + 1, 2)); ax.set_yticks(np.arange(44, 50.1, 1) if n == 9 else np.arange(45, 50.1, 1)); s = "" if n == 9 else " without hole"; ax.set_xlabel(f"Validation mask AP{s} (%)"); ax.set_ylabel(f"Test mask AP{s} (%)", labelpad=3)
letter(axs[0], "(a)"); letter(axs[1], "(b)")
fig.legend([Line2D([], [], **mk(c, 1.15)) for c in C], [NAME[c] for c in C], loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(.53, -.012), handletextpad=.2, columnspacing=1.6, labelspacing=.35)
save(fig, "fig_valtest")
