"""Smallest difference detected with 80% power (two-sided 5% Welch test) against seeds per configuration; band = 95% CI of the seed SD."""
from fig_common import *
D = runs()
S = 200000; rng = np.random.default_rng(0)


def mde(n):
    z = rng.standard_normal(S) * np.sqrt(2 / n); va, vb = (rng.chisquare(n - 1, S) / (n - 1) / n for _ in "ab")
    q = stats.t.ppf(.975, (va + vb) ** 2 / ((va ** 2 + vb ** 2) / (n - 1))) * np.sqrt(va + vb); a, b = 0., 60.
    for _ in range(30):
        m = (a + b) / 2; a, b = (a, m) if np.mean(abs(z + m) > q) >= .8 else (m, b)
    return b


N = np.arange(3, 31); K = np.array([mde(n) for n in N])
MET = [("qm", "Threshold-free mIoU", "#4a4a4a", "-"), ("test", "Class-mean AP", "#6a4ce2", "-"), ("nohole", "AP without $\\it{hole}$", "#b8860b", "--"), ("iw", "Instance-weighted AP", "#0f7f8c", "-.")]
fig, ax = plt.subplots(figsize=(5, 2.8)); fig.subplots_adjust(left=.1, right=.7, top=.97, bottom=.155)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_axisbelow(True); ax.grid(axis="y", color=GRID, lw=.5)
ax.axvline(5, color=INK2, lw=.8, ls=(0, (6, 4)), zorder=1); ax.text(5.12, 6.6, "$n=5$ (this study)", fontsize=8.5, color=INK, va="center")
for m, lab, c, ls in MET:
    sd, lo, hi = pooled_sd(D, m)
    ax.fill_between(N, K * lo, K * hi, color=c, alpha=.13, lw=0); ax.plot(N, K * sd, color=c, lw=1.6, ls=ls)
    v = K[2] * sd; ax.plot(5, v, "o", ms=5, color=c, mec="w", mew=.6, zorder=5)
    ax.text(31.5, K[-1] * sd, lab, va="center", fontsize=8.5, color=INK, clip_on=False)
    print(m, "detectable with n=5: %.2f" % v, [round(K[2] * x, 2) for x in (lo, hi)], "n for 1 pp", N[np.argmax(K * sd <= 1)])
ax.set_xlim(3, 30); ax.set_ylim(.15, 8); t = [3, 5, 8, 10, 15, 20, 30]; ax.set_xticks(t, map(str, t)); ax.set_yticks([.25, .5, 1, 2, 4, 8], ["0.25", "0.5", "1", "2", "4", "8"]); ax.minorticks_off()
ax.set_xlabel("Seeds per configuration"); ax.set_ylabel("Detectable difference (pp)")
save(fig, "fig_power")
