"""Single-seed differences for three contrasts and four metrics: 25 seed pairings, 5 matched, five-seed mean with Welch 95% CI.

The vertical position of the gray dots is random and has no meaning; it differs from the printed figure."""
from fig_common import *
from matplotlib.lines import Line2D
R = runs()


def pairs(a, b, m):
    A, B = R[R.configuration == a], R[R.configuration == b]
    return pd.DataFrame([dict(seed_a=s, matched=int(s == t), diff=x - y) for s, x in zip(A.seed, A[m]) for t, y in zip(B.seed, B[m])])


MET = [("val", "Validation AP"), ("test", "Test AP"), ("nohole", "Test AP\nwithout $\\it{hole}$"), ("iw", "Instance-\nweighted AP")]
CON = [(("Base+W", "Base"), "Base+W", "Base+W \u2212 Base"), (("Base+M", "Base"), "Base+M", "Base+M \u2212 Base"), (("Base+MW", "Base+W"), "Base+MW", "Base+MW \u2212 Base+W")]
fig, axs = plt.subplots(1, 3, figsize=(6.5, 3.2), sharex=True, sharey=True); rng = np.random.default_rng(3)
fig.subplots_adjust(left=.125, right=.992, top=.915, bottom=.225, wspace=.06)
for k, (ax, (c, cell, lab)) in enumerate(zip(axs, CON)):
    ax.axvline(0, color=INK, lw=.8, zorder=1); ax.set_axisbelow(True); ax.grid(axis="x", color=GRID, lw=.5)
    for i, (m, _) in enumerate(MET):
        d = pairs(*c, m); assert len(d) == 25; mean, (lo, hi) = welch(*(R.loc[R.configuration == x, m].to_numpy(float) for x in c))
        un, ma = d[d.matched == 0], d[d.matched == 1]; assert len(ma) == 5
        ax.plot(un["diff"], i + .16 + np.linspace(-.13, .13, 20)[rng.permutation(20)], "o", ms=3.4, mfc="#b9b9b9", mec="w", mew=.3, zorder=2)
        ym = i + .16 + np.linspace(-.15, .15, 5)[[1, 4, 2, 0, 3]][np.argsort(np.argsort(ma["diff"].values))]
        ax.plot(ma["diff"], ym, **mk(cell, .88, zorder=3))
        ax.plot([lo, hi], [i - .24] * 2, color=INK, lw=1.4, zorder=3); ax.plot(mean, i - .24, "o", ms=5, color=INK, mec="w", mew=.6, zorder=4)
        print(c, m, "mean %.2f [%.2f, %.2f] range %.2f %.2f" % (mean, lo, hi, d["diff"].min(), d["diff"].max()))
        if k == 0 and m == "val":
            s = ma.reset_index(drop=True); j = s.index[s.seed_a == 42][0]; v = s["diff"][j]
            ax.plot(v, ym[j], "o", ms=9.5, mfc="none", mec=INK, mew=.9, zorder=5)
            ax.text(v + .1, i - .07 if ym[j] > i + .1 else i + .38, "+%.1f" % v, ha="left", va="center", fontsize=8.5, color=INK)
    letter(ax, "(%s)" % "abc"[k]); ax.text(.13, 1.02, lab, transform=ax.transAxes, va="bottom", fontsize=9.5, color=INK)
    ax.set_yticks(range(4), [m[1] for m in MET]); ax.set_ylim(3.5, -.5); ax.set_xlim(-4.9, 4.9); ax.set_xticks(range(-4, 5, 2), ["\u22124", "\u22122", "0", "+2", "+4"])
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    for y in (.5, 1.5, 2.5): ax.axhline(y, color=GRID, lw=.5, zorder=0)
axs[1].set_xlabel("Difference (percentage points)")
h = [Line2D([], [], marker="o", ls="none", ms=3.8, mfc="#b9b9b9", mec="w", mew=.3), tuple(Line2D([], [], **mk(c)) for c in ("Base+W", "Base+M", "Base+MW")), Line2D([], [], color=INK, lw=1.4, marker="o", ms=5, mec="w", mew=.6)]
from matplotlib.legend_handler import HandlerTuple
fig.legend(h, ["different seeds (20)", "same seed (5)", "five-seed mean with Welch 95% CI"], loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.55, -.012),
           handler_map={tuple: HandlerTuple(ndivide=None, pad=.3)}, handlelength=2.6, columnspacing=1.8)
save(fig, "fig_pairings")
