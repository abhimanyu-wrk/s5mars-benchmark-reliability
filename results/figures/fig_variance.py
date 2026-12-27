"""(a) share of the seed and test-image variance of class-mean AP by class; (b) between-model differences split into hole and the rest."""
from fig_common import *
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
D = pd.read_csv(f"{DATA}/variance_shares.csv"); E = pd.read_csv(f"{DATA}/variance_contrasts.csv").set_index("contrast"); R = runs()
P = {c: R.loc[R.configuration == c, [f"test_mask_AP[{k}]" for k in CLS]].to_numpy(float) / 9 for c in list(NAME)[:6] + ["Base-full"]}
r = np.concatenate([x - x.mean(0) for x in list(P.values())[:5]]); m = r.sum(1)      # the shares of the seed variance follow from the run table
assert np.allclose((r * m[:, None]).sum(0) / (m ** 2).sum(), D[D.source == "seed"].set_index("class").share[CLS], atol=1e-6); O = ["bedrock", "rock", "soil", "ridge", "sand", "sky", "rover", "trace", "hole"]
fig = plt.figure(figsize=(6.5, 3.2)); a = fig.add_axes([.093, .235, .27, .69]); b = fig.add_axes([.675, .235, .315, .69])
for s, dy, m, c, f in (("seed", -.17, "o", INK, INK), ("image", .17, "s", "#8a8a8a", "w")):
    d = D[D.source == s].set_index("class").loc[O]; y = np.arange(9) + dy
    a.hlines(y, 100 * d.ci95_low, 100 * d.ci95_high, color=c, lw=1.1); a.plot(100 * d.share, y, m, ms=4.4, color=c, mfc=f, mew=1, zorder=3)
    print(s, (100 * d.share).round(1).to_dict())
d = D[D.source == "seed"].set_index("class").loc[O]
for i, c in enumerate(O):
    a.text(1.24, i, f"{int(d.instances[c]):,}", transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=8.5)
    a.text(1.53, i, "%.2f%%" % (100 * d.instance_share[c]), transform=a.get_yaxis_transform(), ha="right", va="center", fontsize=8.5)
a.text(1.30, -.85, "test instances", transform=a.get_yaxis_transform(), ha="center", va="center", fontsize=8.5)
a.axvline(0, color=INK, lw=.7, zorder=0); a.set_axisbelow(True); a.grid(axis="x", color=GRID, lw=.5); a.set_yticks(range(9), O, style="italic"); a.set_ylim(8.5, -.5); a.set_xlim(-15, 115)
a.set_xticks(range(0, 101, 25)); a.tick_params(axis="y", length=0); a.spines["left"].set_visible(False); a.set_xlabel("Share of variance (%)"); a.axhspan(7.5, 8.5, color="#f0f0f0", zorder=-1, lw=0)
letter(a, "(a)", x=-.335)
C = [("Base+W - Base", "Base+W \u2212\nBase"), ("Base+M - Base", "Base+M \u2212\nBase"), ("Base+MW - Base", "Base+MW \u2212\nBase"), ("Base-full - Base", "Base-full \u2212\nBase"), ("Mask2Former - Base+W", "Mask2Former\n\u2212 Base+W"), ("Mask2Former - Base-full", "Mask2Former\n\u2212 Base-full")]
for i, (c, _) in enumerate(C):
    r = E.loc[c]; a_, b_ = c.split(" - "); x = P[a_].mean(0) - P[b_].mean(0); assert np.allclose([x.sum(), x[8], x[:8].sum()], [r["diff"], r.hole, r.others], atol=2e-5)
    for v, ci, dy, f in ((r.hole, [r.hole_ci95_low, r.hole_ci95_high], -.19, "#858585"), (r.others, [r.others_ci95_low, r.others_ci95_high], .19, "#d4d4d4")):
        b.barh(i + dy, v, .34, color=f, lw=0, zorder=2); b.plot(ci, [i + dy] * 2, color=INK, lw=1, zorder=3)
    b.plot(r["diff"], i, "D", ms=5, color=INK, mec="w", mew=.8, zorder=6)
    print(c, r.to_dict())
b.axvline(0, color=INK, lw=.7, zorder=5); b.set_axisbelow(True); b.grid(axis="x", color=GRID, lw=.5); b.set_yticks(range(6), [x[1] for x in C]); b.set_ylim(5.55, -.55); b.set_xlim(-2.4, 3.9)
b.set_xticks([-2, -1, 0, 1, 2, 3], ["\u22122", "\u22121", "0", "+1", "+2", "+3"]); b.tick_params(axis="y", length=0); b.spines["left"].set_visible(False); b.set_xlabel("Contribution to AP difference (pp)"); letter(b, "(b)", x=-.36)
k = dict(frameon=False, handletextpad=.5, columnspacing=1.2, borderpad=0)
fig.legend([Line2D([], [], marker="o", color=INK, lw=1.1, ms=4.4), Line2D([], [], marker="s", color="#8a8a8a", mfc="w", lw=1.1, ms=4.4)], ["training seed", "test images"], loc="lower center", ncol=2, bbox_to_anchor=(.29, .005), handlelength=1.8, **k)
fig.legend([Patch(fc="#858585"), Patch(fc="#d4d4d4"), Line2D([], [], color=INK, marker="D", ms=5, ls="none")], ["$\\it{hole}$", "other eight classes", "total"], loc="lower center", ncol=3, bbox_to_anchor=(.78, .005), handlelength=1.1, **k)
save(fig, "fig_variance")
