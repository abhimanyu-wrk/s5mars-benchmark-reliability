"""Rebuild the result tables of the paper from the per-run CSV files and compare them with the published LaTeX tables.

Usage (from any folder):
    python reproduce_tables.py                     print the main numbers, write derived/*.csv and the table rows derived/tab_*.tex
    python reproduce_tables.py --check             also compare every table row, and the statistics quoted in the text, with reference/
    python reproduce_tables.py --check --reference DIR     compare with the tab_*.tex files of another folder

Needs numpy, scipy and the relieval package (installed, or in ../relieval). No GPU, images or checkpoints.
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "relieval"))
from relieval import contrast_intervals, holm, instance_weighted_ap, paired, tost, welch  # noqa: E402

CLASSES = ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"]
DESIGN = ["Base", "Base+W", "Base+M", "Base+MW"]
MASKDINO = DESIGN + ["Base+MW'"]
FULL = "Base-full"                                 # Base with completely loaded pretrained weights
MODELS = MASKDINO + [FULL, "Mask2Former", "YOLO11m-seg"]
CONTRASTS = [("Base+W", "Base"), ("Base+M", "Base"), ("Base+MW", "Base+W"), ("Base+MW", "Base")]
PRIMARY_CONTRASTS = [CONTRASTS[i] for i in (0, 2, 3)]
AP, XS = "test_mask_AP", "xs_ai4_mIoU_qm"          # the two primary measures
NO_HOLE, HOLE, WEIGHTED = "test_mask_AP_without_hole", "test_mask_AP[hole]", "test_mask_AP_instance_weighted"
SIX = "test_mask_AP_six_frequent"                 # sky, ridge, soil, sand, bedrock, rock; derived columns are added by derive()
GROUND = "test_mask_AP_ground"                     # soil, sand, bedrock, rock
MAIN = [("Validation AP", "val_mask_AP"), ("Class-mean AP", AP), (r"\quad AP without \emph{hole}", NO_HOLE), (r"\quad \emph{Hole} AP", HOLE),
        (r"\quad Natural-class AP", SIX), (r"\quad Ground-class AP", GROUND), ("Instance-weighted AP", WEIGHTED), ("Void-aware AP", "test_voidaware_mask_AP"), ("Box AP", "test_box_AP"),
        (r"mIoU, $\tau=0.30$", "test_mIoU_tau0.30"), ("mIoU, threshold-free", "test_mIoU_qm"),
        (r"PQ, score $\geq0.3$", "test_PQ_thr0.30"), (r"PQ, score $\geq0.5$", "test_PQ_thr0.50")]
CONTRAST_ROWS = [("Validation AP", "val_mask_AP"), (r"Class-mean AP$^{\ast}$", AP), (r"\quad AP without \emph{hole}", NO_HOLE),
                 (r"\quad Natural-class AP", SIX), ("Void-aware AP", "test_voidaware_mask_AP"), (r"Cross-sensor mIoU$^{\ast}$", XS)]
FURTHER = [x for x in MAIN if x[1] in (GROUND, WEIGHTED, "test_box_AP") or "PQ" in x[1]]      # these rows are in the supplement (tab_main_more)
MORE_ROWS = [x for x in MAIN if x[1] == WEIGHTED or "mIoU" in x[1] or "PQ" in x[1]]
NOISE_ROWS = [("Validation AP", "val_mask_AP"), (r"\quad without \emph{hole}", "val_mask_AP_without_hole"), ("Class-mean AP", AP), (r"\quad without \emph{hole}", NO_HOLE),
              (r"\quad natural classes", SIX), ("Void-aware AP", "test_voidaware_mask_AP"), ("mIoU, threshold-free", "test_mIoU_qm"),
              (r"\quad without \emph{hole}", "test_mIoU_qm_without_hole"), (r"\quad natural classes", "test_mIoU_qm_natural"), (r"mIoU, $\tau=0.30$", "test_mIoU_tau0.30")]
FACTOR_ROWS = [("Validation AP", "val_mask_AP"), ("Class-mean AP", AP), (r"\quad AP without \emph{hole}", NO_HOLE), (r"\quad Natural-class AP", SIX),
               ("Void-aware AP", "test_voidaware_mask_AP"), ("mIoU, threshold-free", "test_mIoU_qm")]
B, BW, BMW = "Base", "Base+W", "Base+MW"
CONTROLS = [(B, 42, B), (BW, 42, BW), ("Base+M", 42, "Base+M"), (BMW, 42, BMW)] + [(c, 42, c.replace(" x", r" $\times").replace(" only", "$ only")) for c in (
    "Base, classification loss x1.25 only", "Base, box losses x1.25 only", "Base, mask losses x0.85 only")] + [(c, s, c) for c, s in (
        ("Base, weights (1.40, 0.70)", 42), ("Base, weights (0.85, 1.25)", 42), ("Base + texture module", 42), ("Base + texture + context modules", 42),
        ("Base+W + query memory", 42), ("Base+MW, context module without FFN", 42), ("Base+MW, identity initialization", 42),
        ("Base+MW, identity initialization", 123), ("Base+W, grayscale images", 42), ("Mask2Former, loss weighting", 42), ("YOLO11m-seg, input 512", 42), ("YOLO11m-seg, input 512", 123))]


def load(name):
    with open(os.path.join(HERE, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def derive(rows):
    """Add class averages that are not columns of the CSV file."""
    for r in rows:
        for new, pre, n in ((SIX, "test_mask_AP", 6), ("val_mask_AP_without_hole", "val_mask_AP", 8), ("test_mIoU_qm_without_hole", "test_IoU_qm", 8), ("test_mIoU_qm_natural", "test_IoU_qm", 6), (GROUND, "test_mask_AP", 4)):
            x = [r["%s[%s]" % (pre, c)] for c in (CLASSES[2:6] if new == GROUND else CLASSES[:n])]
            r[new] = "" if "" in x else str(np.mean([float(v) for v in x]))
    return rows


class Runs:
    def __init__(self, rows):
        self.rows = rows

    def seeds(self, configuration, metric):
        """{seed: value} of one configuration (runs without the value are left out)."""
        return {int(r["seed"]): float(r[metric]) for r in self.rows if r["configuration"] == configuration and r.get(metric, "") != ""}

    def values(self, configuration, metric):
        return np.array(list(self.seeds(configuration, metric).values()))

    def one(self, configuration, seed, metric):
        return self.seeds(configuration, metric).get(seed)


# ---------------------------------------------------------------- table rows, formatted as in the paper
def row(*cells):
    return " & ".join(cells) + r" \\"


def tex(name):
    return name.replace("'", "$'$")


def ms(v):
    return "--" if not len(v) else "%.1f $\\pm$ %.1f" % (v.mean(), v.std(ddof=1)) if len(v) > 1 else "%.1f" % v[0]


def pfmt(p):
    return "$<$0.001" if p < 0.001 else "%.3f" % p if p < 0.1 else "%.2f" % p


def tab_main(s5, further=False):
    return [row("", *map(tex, MODELS)), row("Seeds", *(str(len(s5.values(c, AP))) for c in MODELS))] + [row(lab, *(ms(s5.values(c, m)) for c in MODELS)) for lab, m in MAIN if ((lab, m) in FURTHER) == further]


def tab_perclass(s5):
    n = {r["class"]: int(r["n_gt_instances"]) for r in load("s5mars_test_class_counts.csv")}
    for c in MODELS:       # the instance-weighted column of the CSV follows from the class columns and these counts
        ap = np.stack([s5.values(c, "test_mask_AP[%s]" % k) for k in CLASSES], -1)
        assert np.allclose(instance_weighted_ap(ap, [n[k] for k in CLASSES]), s5.values(c, WEIGHTED), atol=1e-8)
        assert np.allclose(ap[:, :8].mean(1), s5.values(c, NO_HOLE), atol=1e-8)
    return [row("Class", "Instances", *map(tex, MODELS))] + [
        row(k.capitalize(), format(n[k], ","), *(ms(s5.values(c, "test_mask_AP[%s]" % k)) for c in MODELS)) for k in CLASSES]


def tests(s5, metric, a, b):
    return welch(s5.values(a, metric), s5.values(b, metric)), paired(s5.seeds(a, metric), s5.seeds(b, metric))


def tab_contrasts(s5, rows=CONTRAST_ROWS):
    out = [row("", "Weighting", "Modules, default weights", "Modules, given W", "Both"), row("Measure", *("%s $-$ %s" % c for c in CONTRASTS))]
    for lab, m in rows:
        t = [tests(s5, m, *c) for c in CONTRASTS]
        out += [row(lab, *("$%+.2f$ ($%+.2f$, $%+.2f$)" % (w["diff"], *w["ci"]) for w, _ in t)), row("", *("%s / %s" % (pfmt(w["p"]), pfmt(p["p"])) for w, p in t))]
    return out


def welch_power(d, sd, n):
    """Power of a two-sided 5% Welch test with n runs per group, by simulation (fixed random numbers)."""
    z = np.random.default_rng(1).standard_normal((2, 40000, n))
    return float((stats.ttest_ind(z[0] + d / sd, z[1], axis=1, equal_var=False).pvalue < 0.05).mean())


def detectable(n):
    """Difference in units of the seed SD that is detected with 80% power."""
    lo, hi = 0.0, 10.0
    for _ in range(12):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if welch_power(mid, 1.0, n) < 0.8 else (lo, mid)
    return hi


def tab_noise(s5):
    out = [row("", "Seed standard", "Pairs differing", "Detectable with", "Seeds to"), row("Measure", "deviation (pp)", r"by $\geq1$ pp (\%)", "five seeds (pp)", "detect 1 pp")]
    d5 = detectable(5)
    for lab, m in NOISE_ROWS:
        sd, pairs = pooled_sd(s5, m), [abs(x - y) >= 1 for c in MASKDINO for v in [s5.values(c, m)] for i, x in enumerate(v) for y in v[:i]]
        lo, hi = 2, 200
        while lo < hi:
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if welch_power(1.0, sd, mid) >= 0.8 else (mid + 1, hi)
        out.append(row(lab, "%.2f" % sd, "%.0f" % (100 * np.mean(pairs)), "%.1f" % (d5 * sd), str(lo)))
    return out


def factorial(s5, m):
    """Two-way analysis of the 2 x 2 design: {effect: (estimate, low, high, p)} for weighting, modules and their interaction."""
    y = [s5.values(c, m) for c in DESIGN]                          # Base, Base+W, Base+M, Base+MW
    n, s2 = len(y[0]), np.mean([v.var(ddof=1) for v in y])
    df, a = 4 * (n - 1), [v.mean() for v in y]
    out = {}
    for k, w in (("weighting", (-.5, .5, -.5, .5)), ("modules", (-.5, -.5, .5, .5)), ("interaction", (1, -1, -1, 1))):
        e, se = float(np.dot(w, a)), np.sqrt(s2 / n * np.sum(np.square(w)))
        h = stats.t.ppf(0.975, df) * se
        out[k] = (e, e - h, e + h, 2 * stats.t.sf(abs(e / se), df))
    return out


def tab_factorial(s5):
    out = [row("Measure", "Weighting", "Modules", "Interaction")]
    for lab, m in FACTOR_ROWS:
        out.append(row(lab, *("$%+.2f$ ($%+.2f$, $%+.2f$), %s" % (*e[:3], pfmt(e[3])) for e in factorial(s5, m).values())))
    return out


def tab_iou(s5):
    cs = MASKDINO + [FULL, "Mask2Former"]
    return [row("Class", *map(tex, cs))] + [row(k.capitalize(), *(ms(s5.values(c, "test_IoU_qm[%s]" % k)) for c in cs)) for k in CLASSES] + [
        row("Mean", *(ms(s5.values(c, "test_mIoU_qm")) for c in cs)), row(r"Mean without \emph{hole}", *(ms(s5.values(c, "test_mIoU_qm_without_hole")) for c in cs))]


def tab_controls(s5):
    m = ["val_mask_AP", AP, NO_HOLE, HOLE, WEIGHTED, "test_mIoU_qm", XS]
    f = lambda x: "--" if x is None else "%.1f" % x
    return [row("", "", "Validation", "Class-mean", "AP without", r"\emph{Hole}", "Instance-", "mIoU, threshold-", "Cross-sensor"),
            row("Run", "Seed", "AP", "AP", r"\emph{hole}", "AP", "weighted AP", "free", "mIoU")] + [row(lab, str(s), *(f(s5.one(c, s, k)) for k in m)) for c, s, lab in CONTROLS]


def tab_transfer(s5):
    k = ["xs_ai4_IoU_qm[%s]" % c for c in ("Soil", "Bedrock", "Sand", "Big Rock")] + [XS]
    return [row("Model", "Seeds", "Soil", "Bedrock", "Sand", "Big rock", "Mean")] + [row(tex(c), str(len(s5.values(c, XS))), *(ms(s5.values(c, m)) for m in k)) for c in MASKDINO]


def tab_cost():
    out = [row("", "Parameters", "", r"\multicolumn{2}{c}{Images per second}", "Peak memory"), row("Model", "(M)", "GFLOPs", "FP32", "FP16", "(MB, FP32)")]
    for r in load("complexity.csv"):
        if r["reported_in"] == "model size and speed":
            out.append(row(r["model"].split(" (")[0], *("%.1f" % float(r[k]) for k in ("params_M", "GFLOPs", "FPS_FP32", "FPS_FP16")), "%.0f" % float(r["peak_memory_FP32_MB"])))
    return out


def tab_synmars():
    d, out = Runs(load("synmars_runs.csv")), [row("Model", "Split", "Box AP", "Mask AP", r"mIoU ($\tau=0.30$)")]
    f = lambda c, m: "%.2f" % d.one(c, 42, m)
    for sp, lab in (("val", "Validation"), ("test", "Test route")):
        out += [row(tex(c), lab, *(f(c, "%s_%s" % (sp, m)) for m in ("box_AP", "mask_AP", "mIoU_tau0.30"))) for c in ("Base", "Base+MW'")]
    out.append(row(r"\multicolumn{3}{l}{Test route, by class (Base+MW$'$)}", "Mask AP", "IoU"))
    cl = sorted(("sky", "ridge", "big rock", "soil", "bedrock", "small rock", "sand", "gravel"), key=lambda c: -d.one("Base+MW'", 42, "test_mask_AP[%s]" % c))
    return out + [row(r"\multicolumn{3}{l}{%s}" % c.capitalize(), f("Base+MW'", "test_mask_AP[%s]" % c), f("Base+MW'", "test_IoU_tau0.30[%s]" % c)) for c in cl]


# ---------------------------------------------------------------- bootstrap and the statistics quoted in the text
def bootstrap(s5):
    """Seeds and test images, or seeds and sols, resampled together: {(unit, metric, contrast): intervals of relieval.contrast_intervals}."""
    out = {}
    for unit in ("images", "sols"):
        z, rng = np.load(os.path.join(HERE, "bootstrap_%s.npz" % unit)), np.random.default_rng(1)
        conf = [next(r["configuration"] for r in s5.rows if r["run_id"] == str(i)) for i in z["run_ids"]]
        for name, col in (("class_mean", AP), ("without_hole", NO_HOLE)):
            v = z[name] if unit == "images" else np.nanmean(z["class_ap"].astype(float)[:, :, :9 if name == "class_mean" else 8], -1)
            for a, b in PRIMARY_CONTRASTS:
                A, B_ = ([i for i, c in enumerate(conf) if c == x] for x in (a, b))
                out[unit, col, (a, b)] = contrast_intervals(v[A], v[B_], s5.values(a, col), s5.values(b, col), rng)
    return out


def pooled_sd(s5, metric):
    d = np.concatenate([s5.values(c, metric) - s5.values(c, metric).mean() for c in MASKDINO])
    return float(np.sqrt((d ** 2).sum() / (len(d) - len(MASKDINO))))


def text_values(s5, boot):
    """Statistics quoted in the text, by the keys of reference/text_values.csv."""
    mw = welch(s5.values(BMW, AP), s5.values(BW, AP))
    b, sol = boot["images", AP, (BMW, BW)], boot["sols", AP, (BMW, BW)]
    p = holm({(m, c): tests(s5, m, *c)[0]["p"] for m in (AP, XS) for c in PRIMARY_CONTRASTS})
    allv = lambda m: np.concatenate([s5.values(c, m) for c in MASKDINO])
    val8 = np.mean([allv("val_mask_AP[%s]" % c) for c in CLASSES[:8]], 0)
    pair = lambda m: 2 * stats.norm.sf(1 / (np.sqrt(2) * pooled_sd(s5, m)))
    v = {"holm_min_p": min(p.values()), "tost_p_1.0": tost(mw, 1.0), "tost_p_1.5": tost(mw, 1.5), "boot_images_ci95_low": b["hier_ci95"][0], "boot_images_ci95_high": b["hier_ci95"][1],
         "boot_images_ci90_low": b["hier_ci90"][0], "boot_images_ci90_high": b["hier_ci90"][1], "boot_sols_max_shift": max(abs(np.subtract(b["hier_ci95"], sol["hier_ci95"]))),
         "sd_val": pooled_sd(s5, "val_mask_AP"), "sd_test": pooled_sd(s5, AP), "share_pairs_1pp_val": 100 * pair("val_mask_AP"), "share_pairs_1pp_test": 100 * pair(AP),
         "hole_part_of_weighting_gain": (s5.values(BW, HOLE).mean() - s5.values(B, HOLE).mean()) / 9,
         "spearman_val_test": stats.spearmanr(allv("val_mask_AP"), allv(AP))[0], "spearman_val_without_hole_test": stats.spearmanr(val8, allv(AP))[0], "spearman_both_without_hole": stats.spearmanr(val8, allv(NO_HOLE))[0],
         "share_pairs_1pp_test_without_hole": 100 * pair(NO_HOLE),
         "first_result_val_gain": s5.one(BW, 42, "val_mask_AP") - s5.one(B, 42, "val_mask_AP"), "seed42_test_gain": s5.one(BW, 42, AP) - s5.one(B, 42, AP)}
    ai = Runs(load("ai4mars_runs.csv"))
    v.update({"ai4mars_round1_AP": np.mean([ai.one(c, 42, AP) for c in (B, "Base+MW'")]), "ai4mars_round2_AP": np.mean([ai.one(c, 42, AP) for c in (BW, BMW)])})
    return {k: float(x) for k, x in v.items()}


# ---------------------------------------------------------------- comparison
def table_rows(text):
    body = text[text.index(r"\begin{tabular}"):text.index(r"\end{tabular}")]
    return [" ".join(x.split()) for x in body.split("\n") if x.rstrip().endswith(r"\\") and "&" in x]


def check(name, lines, folder):
    path = os.path.join(folder, name + ".tex")
    if not os.path.exists(path):
        print("%-14s not in the reference folder, skipped" % name)
        return 0
    with open(path, encoding="utf-8") as f:
        ref = table_rows(f.read())
    new = [" ".join(x.split()) for x in lines]
    bad = [(a, b) for a, b in zip(ref, new) if a != b]
    n = len(bad) + abs(len(ref) - len(new))
    print("%-14s %2d rows rebuilt, %2d in the paper, %d mismatches" % (name, len(new), len(ref), n))
    for a, b in bad:
        print("   paper:   %s\n   rebuilt: %s" % (a, b))
    return n


def check_text(values):
    bad = 0
    R = load(os.path.join("reference", "text_values.csv"))
    for r in R:
        x, d = values[r["key"]], len(r["value"].partition(".")[2])
        ok = {"=": "%.*f" % (d, x) == r["value"], "<": x < float(r["value"]), ">=": x >= float(r["value"])}[r["relation"]]
        bad += not ok
        if not ok:
            print("   text value %s: paper %s %s, recomputed %.4f" % (r["key"], r["relation"], r["value"], x))
    print("%-14s %2d values recomputed, %d mismatches" % ("text values", len(R), bad))
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--reference", default=os.path.join(HERE, "reference"))
    a = ap.parse_args()
    s5 = Runs(derive(load("s5mars_runs.csv")))
    T = dict(tab_main=tab_main(s5), tab_main_more=tab_main(s5, True), tab_contrasts=tab_contrasts(s5), tab_perclass=tab_perclass(s5), tab_cost=tab_cost(), tab_controls=tab_controls(s5),
             tab_transfer=tab_transfer(s5), tab_synmars=tab_synmars(), tab_contrasts_more=tab_contrasts(s5, MORE_ROWS), tab_noise=tab_noise(s5),
             tab_factorial=tab_factorial(s5), tab_iou=tab_iou(s5))
    boot = bootstrap(s5)
    values = text_values(s5, boot)

    out = os.path.join(HERE, "derived")
    os.makedirs(out, exist_ok=True)

    def write(name, head, rows):
        with open(os.path.join(out, name), "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([head] + rows)
    for name, lines in T.items():
        with open(os.path.join(out, name + ".tex"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
    write("s5mars_means.csv", ["metric", "configuration", "n", "mean", "sd"],
          [[m, c, len(v), "%.4f" % v.mean(), "%.4f" % v.std(ddof=1)] for _, m in MAIN + CONTRAST_ROWS[-1:] for c in MODELS for v in [s5.values(c, m)] if len(v)])
    write("s5mars_contrasts.csv", ["metric", "contrast", "diff", "welch_ci95_low", "welch_ci95_high", "welch_p", "paired_p", "n_pairs"],
          [[m, "%s - %s" % c] + ["%.4f" % x for x in (w["diff"], *w["ci"], w["p"], p["p"])] + [len(p["seeds"])] for _, m in CONTRAST_ROWS + MORE_ROWS for c in CONTRASTS for w, p in [tests(s5, m, *c)]])
    write("s5mars_factorial.csv", ["metric", "effect", "estimate", "ci95_low", "ci95_high", "p"],
          [[m, k] + ["%.4f" % x for x in e] for _, m in FACTOR_ROWS for k, e in factorial(s5, m).items()])
    write("s5mars_bootstrap.csv", ["resampled", "metric", "contrast", "ci95_low", "ci95_high", "ci90_low", "ci90_high"],
          [["seeds and " + u, m, "%s - %s" % c] + ["%.4f" % x for x in (*r["hier_ci95"], *r["hier_ci90"])] for (u, m, c), r in boot.items()])
    write("text_values.csv", ["key", "value"], [[k, "%.4f" % v] for k, v in values.items()])

    for c in MODELS:
        v = s5.values(c, AP)
        print("%-12s class-mean test AP %.2f +- %.2f (n=%d)" % (c, v.mean(), v.std(ddof=1), len(v)))
    for c in CONTRASTS:
        w, p = tests(s5, AP, *c)
        print("%-17s %+.2f pp, Welch p=%.3f, 95%% CI [%+.2f, %+.2f], paired p=%.3f" % ("%s - %s" % c, w["diff"], w["p"], *w["ci"], p["p"]))
    print("written to", os.path.join(os.path.basename(HERE), "derived"))
    if not a.check:
        return 0
    print()
    bad = sum(check(k, v, a.reference) for k, v in T.items()) + check_text(values)
    print("all tables and text values reproduced" if bad == 0 else "%d mismatches" % bad)
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
