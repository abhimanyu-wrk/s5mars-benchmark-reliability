"""Best mask IoU of every run on each of the 12 hole instances of the test split."""
from fig_common import *
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
D = pd.read_csv(f"{DATA}/hole_instances.csv")
CELLS = ["Base", "Base+W", "Base+M", "Base+MW", "Base+MW'", "Base-full", "Mask2Former", "YOLO11m-seg"]; SEEDS = [42, 123, 2024, 7, 99]; GAP = .45
cm = LinearSegmentedColormap.from_list("b", ["#e3effc", "#9dc8f7", "#519ced", "#1b64be", "#0b2f63"])
fig = plt.figure(figsize=(6.5, 3.4)); ax = fig.add_axes([.185, .215, .745, .675]); x = 0; nm = 0; cen = {}; ticks = []
inst = D.drop_duplicates("instance").set_index("instance").sort_index(); imgs = list(dict.fromkeys(inst.image_id)); off = {i: .3 * imgs.index(inst.image_id[i]) for i in inst.index}; Y = {i: i - 1 + off[i] for i in inst.index}
for c in CELLS:
    x += .75 * (c in ("Base-full", "Mask2Former", "YOLO11m-seg"))
    ss = [s for s in SEEDS if ((D.configuration == c) & (D.seed == s)).any()]; x0 = x
    for s in ss:
        d = D[(D.configuration == c) & (D.seed == s)].set_index("instance"); assert len(d) == 12; ticks.append((x, s))
        for i in d.index:
            v = d.best_iou[i]
            if v == 0:
                ax.plot(x, Y[i], marker="x", ms=3, color="#9a9a9a", mew=.7); ax.add_patch(Rectangle((x - .47, Y[i] - .47), .94, .94, fc="w", ec="#c8c8c8", lw=.5)); continue
            ax.add_patch(Rectangle((x - .47, Y[i] - .47), .94, .94, fc=cm(v), lw=0))
            if d["best_iou_score_0.30"][i] >= .5:
                ax.plot(x, Y[i], "o", ms=3.6, mfc="w", mec=INK, mew=.5); nm += c not in ("Base-full", "Mask2Former", "YOLO11m-seg")
        x += 1
    cen[c] = (x0 + x - 1) / 2; x += GAP
xm = x - GAP
ax.set_xlim(-.6, xm - .4); ax.set_ylim(max(Y.values()) + .55, -.55)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks([t[0] for t in ticks], [str(t[1]) for t in ticks], rotation=90, fontsize=8); ax.tick_params(length=0, pad=1.5); ax.set_xlabel("Training seed", labelpad=2)
ax.set_yticks([Y[i] for i in Y], [f"{round(inst.area_px[i]):,}" for i in Y], fontsize=8.5)
for i in Y: ax.text(-.128, Y[i], str(i), transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8.5, weight="bold")   # number in audit_holes
for c in CELLS: ax.text(cen[c], -.75, {"YOLO11m-seg": "YOLO11m-\nseg", "Mask2Former": "Mask2\nFormer", "Base-full": "Base-\nfull", "Base+MW'": "Base+\nMW\u2032"}.get(c, NAME[c]), ha="center", va="bottom", fontsize=8.5)
T = ax.get_yaxis_transform()
for k, im in enumerate(imgs):
    y = [Y[i] for i in Y if inst.image_id[i] == im]; ax.plot([-.165] * 2, [y[0] - .4, y[-1] + .4], transform=T, color=INK2, lw=.9, clip_on=False)
    ax.text(-.178, np.mean(y), "(%s)" % "abcdefgh"[k], transform=T, ha="right", va="center", fontsize=9)
ax.text(-.128, -.75, "no.", transform=T, ha="right", va="bottom", fontsize=8.5); ax.text(-.2, -.75, "image", transform=T, ha="center", va="bottom", fontsize=8.5); ax.text(-.05, -.75, "area\n(px)", transform=T, ha="center", va="bottom", fontsize=8.5)
ca = fig.add_axes([.945, .33, .014, .4]); cb = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(0, 1), cm), cax=ca); cb.set_ticks([0, .5, 1]); cb.outline.set_linewidth(.4); ca.set_title("Best\nIoU", fontsize=8.5, pad=4); ca.tick_params(labelsize=8, length=2)
print("Mask DINO mean marked per run", nm / 23, {i: int((D[(D.instance == i) & ~D.configuration.isin(["Base-full", "Mask2Former", "YOLO11m-seg"])].best_iou >= .5).sum()) for i in range(1, 13)}); print(inst[["image_id", "area_px"]].T.to_string())
from matplotlib.lines import Line2D
fig.legend([Line2D([], [], marker="o", ls="none", ms=3.6, mfc="w", mec=INK, mew=.5), Line2D([], [], marker="x", ls="none", ms=3.5, color="#9a9a9a", mew=.8)], ["IoU $\\geq$ 0.5 with score $\\geq$ 0.3", "no overlapping $\\it{hole}$ detection"],
           loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.55, -.012), handletextpad=.2)
save(fig, "fig_holes_matrix")
