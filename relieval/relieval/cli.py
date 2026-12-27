"""Command line interface: relieval {ap,void-clip,qm,bootstrap,compare,calibration,overlap} --help"""
import argparse
import csv
import json
import sys

import numpy as np

from . import ap as ap_mod
from . import bootstrap as bs
from . import calibration, overlap, semantic, stats, void
from .matching import class_ap, load_coco, match


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _dump(obj, path):
    text = json.dumps(obj, indent=1)
    if path:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)


def cmd_ap(a):
    m = match(a.gt, a.dt, a.iou_type, a.max_dets)
    rows = ap_mod.per_class_ap(m)
    s = ap_mod.summarize_ap(m, a.rare, a.rare_below)
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("%-20s %8s %8s %8s %8s" % ("class", "GT", "images", "AP", "AP50"))
    for r in rows:
        print("%-20s %8d %8d %8.2f %8.2f" % (r["name"], r["n_gt"], r["n_images"], r["ap"], r["ap50"]))
    print("class-mean AP              %.2f" % s["class_mean"])
    if s["rare"]:
        print("  without %-18s %.2f" % (", ".join(s["rare"]), s["class_mean_without_rare"]))
    print("instance-weighted AP       %.2f" % s["instance_weighted"])


def cmd_void(a):
    look = void.labeled_from_png(a.labels, tuple(a.ignore)) if a.labels else void.labeled_from_gt(a.gt)
    out, info = void.clip_predictions(a.gt, _read(a.dt), look, a.min_area)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(json.dumps(info))
    if info["no_label_map"]:
        print("warning: predictions on images without a label map were dropped", file=sys.stderr)


def cmd_qm(a):
    import os
    import cv2
    gt = load_coco(a.gt)
    cats = sorted(gt.cats)
    index = {c: i for i, c in enumerate(cats)}
    by_image = {}
    for r in _read(a.dt):
        by_image.setdefault(r["image_id"], []).append(r)
    names = ["query-marginal"] + ["tau=%.2f" % t for t in a.tau]
    counts = np.zeros((len(names), len(cats), 2), np.int64)
    missing = 0
    for i, im in gt.imgs.items():
        base = os.path.splitext(im["file_name"])[0]
        raw = None
        for cand in (base, os.path.basename(base)):
            raw = cv2.imread(os.path.join(a.labels, cand + ".png"), cv2.IMREAD_UNCHANGED) if raw is None else raw
        if raw is None:
            missing += 1
            continue
        raw = (raw[:, :, 0] if raw.ndim == 3 else raw).astype(int)
        label = np.where(np.isin(raw, a.ignore), 255, raw - a.label_offset)
        if i in by_image:
            inst = semantic.decode_instances(by_image[i], index)
            maps = [semantic.query_marginal_from_instances(*inst, len(cats))]
            maps += [semantic.rasterize(*inst, tau=t) for t in a.tau]
        else:
            maps = [np.full(label.shape, 255)] * len(names)
        for k, p in enumerate(maps):
            counts[k] += semantic.confusion_counts(p, label, len(cats))
    if missing:
        print("warning: %d images without a label map were skipped" % missing, file=sys.stderr)
    for n, c in zip(names, counts):
        miou, iou = semantic.mean_iou(c)
        print("%-15s mIoU %.2f  " % (n, miou) + " ".join("%s=%.1f" % (gt.cats[k]["name"], v) for k, v in zip(cats, iou)))


def cmd_bootstrap(a):
    models = {("A", p): match(a.gt, p, a.iou_type, a.max_dets) for p in a.a}
    models.update({("B", p): match(a.gt, p, a.iou_type, a.max_dets) for p in a.b})
    if len(models) != len(a.a) + len(a.b):
        sys.exit("a result file is listed twice in one group")
    first = next(iter(models.values()))
    clusters = None
    if a.cluster_regex:
        gt = load_coco(a.gt)
        clusters = bs.cluster_ids([gt.imgs[i]["file_name"] for i in first.image_ids], a.cluster_regex)
    unknown = set(a.rare) - set(first.names)
    if unknown:
        sys.exit("unknown class names: %s" % sorted(unknown))
    boot = bs.bootstrap_class_ap(models, a.n_boot, clusters, a.seed)
    full = {k: class_ap(m) for k, m in models.items()}
    keep = [i for i, n in enumerate(first.names) if n not in a.rare]
    metrics = {"class-mean AP": lambda x: np.nanmean(x, -1)}
    if a.rare:
        metrics["without " + ", ".join(a.rare)] = lambda x: np.nanmean(x[..., keep], -1)
    res = {"resampled": "clusters (%d)" % (clusters.max() + 1) if a.cluster_regex else "images (%d)" % len(first.image_ids)}
    for name, f in metrics.items():
        g = {s: [k for k in models if k[0] == s] for s in "AB"}
        res[name] = bs.contrast_intervals([f(boot[k]) for k in g["A"]], [f(boot[k]) for k in g["B"]],
                                          [f(full[k]) for k in g["A"]], [f(full[k]) for k in g["B"]],
                                          np.random.default_rng(a.seed + 1))
    _dump(res, a.out)


def cmd_compare(a):
    res = {"welch": stats.welch(a.a, a.b)}
    if a.paired:
        if len(a.a) != len(a.b):
            sys.exit("--paired needs the same number of scores, listed in the same seed order")
        res["paired"] = stats.paired(dict(enumerate(a.a)), dict(enumerate(a.b)))
    for m in a.margin:
        res["tost_p_margin_%g" % m] = stats.tost(res["welch"], m)
    _dump(res, None)


def cmd_calibration(a):
    _dump(calibration.detection_ece(match(a.gt, a.dt, a.iou_type, a.max_dets), a.iou, a.min_score), a.out)


def cmd_overlap(a):
    splits = {}
    for item in a.split:
        name, eq, path = item.partition("=")
        if not eq:
            sys.exit("splits are given as name=path, got %r" % item)
        splits[name] = overlap.read_split(path)
    r = overlap.check_splits(splits, a.group_regex)
    if a.out:
        _dump(r, a.out)
    bad = False
    for k, v in r["splits"].items():
        bad |= bool(v["duplicates"])
        print("%-8s %6d entries %6d unique %5d listed more than once" % (k, v["entries"], v["unique"], len(v["duplicates"])))
    for k, v in r["overlap"].items():
        bad |= bool(v)
        print("%-15s %5d shared images" % (k, len(v)))
    for k, v in r["groups"].items():
        print("%-15s %s" % (k, ", ".join("%s: %d" % x for x in v.items())))
    return int(bad and a.strict)


def build_parser():
    p = argparse.ArgumentParser(prog="relieval", description="Reliability checks for COCO-format instance segmentation")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, func, help_, gt=True, dt=True):
        s = sub.add_parser(name, help=help_, description=help_)
        s.set_defaults(func=func)
        if gt:
            s.add_argument("--gt", required=True, help="COCO ground-truth JSON")
        if dt:
            s.add_argument("--dt", required=True, help="COCO results JSON")
        return s

    def det_opts(s):
        s.add_argument("--iou-type", default="segm", choices=["segm", "bbox"])
        s.add_argument("--max-dets", type=int, default=100)

    s = add("ap", cmd_ap, "per-class AP with GT counts; class-mean, rare-class and instance-weighted AP")
    det_opts(s)
    s.add_argument("--rare", nargs="*", default=[], help="classes to leave out of the second mean")
    s.add_argument("--rare-below", type=int, help="also leave out classes with fewer GT instances")
    s.add_argument("--csv", help="write the per-class table")

    s = add("void-clip", cmd_void, "clip predictions to labeled pixels (then run 'ap' on the output)")
    s.add_argument("--labels", help="folder of semantic label PNGs; default: union of the GT masks")
    s.add_argument("--ignore", type=int, nargs="+", default=[0, 255], help="raw label values that mean unlabeled")
    s.add_argument("--min-area", type=int, default=1)
    s.add_argument("--out", required=True)

    s = add("qm", cmd_qm, "query-marginal and thresholded mIoU from instance results")
    s.add_argument("--labels", required=True, help="folder of semantic label PNGs")
    s.add_argument("--ignore", type=int, nargs="+", default=[0, 255])
    s.add_argument("--label-offset", type=int, default=1, help="raw label value of the first class")
    s.add_argument("--tau", type=float, nargs="*", default=[0.1, 0.3, 0.5])

    s = add("bootstrap", cmd_bootstrap, "seed x image or seed x cluster bootstrap of an AP difference", dt=False)
    det_opts(s)
    s.add_argument("--a", nargs="+", required=True, help="result files of group A, one per seed")
    s.add_argument("--b", nargs="+", required=True, help="result files of group B, one per seed")
    s.add_argument("--cluster-regex", help=r"resample clusters keyed by this regex on file names, e.g. '^(\d{4})M[LR]'")
    s.add_argument("--rare", nargs="*", default=[])
    s.add_argument("--n-boot", type=int, default=2000)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out")

    s = add("compare", cmd_compare, "Welch (and paired, TOST) tests on per-seed scores", gt=False, dt=False)
    s.add_argument("--a", type=float, nargs="+", required=True)
    s.add_argument("--b", type=float, nargs="+", required=True)
    s.add_argument("--paired", action="store_true", help="scores are listed in the same seed order")
    s.add_argument("--margin", type=float, nargs="*", default=[], help="equivalence margins for TOST")

    s = add("calibration", cmd_calibration, "detection calibration error (D-ECE)")
    det_opts(s)
    s.add_argument("--iou", type=float, default=0.5)
    s.add_argument("--min-score", type=float, default=0.0)
    s.add_argument("--out")

    s = add("overlap", cmd_overlap, "duplicates and overlap between split files", gt=False, dt=False)
    s.add_argument("split", nargs="+", help="name=path (text list, JSON list or COCO JSON)")
    s.add_argument("--group-regex", help=r"group key, e.g. '^(\d{4})M[LR]' for the Mastcam sol")
    s.add_argument("--strict", action="store_true", help="exit with status 1 on duplicates or shared images")
    s.add_argument("--out", help="write the full report as JSON")
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    return a.func(a) or 0


if __name__ == "__main__":
    sys.exit(main())
