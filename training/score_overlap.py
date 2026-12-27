"""Scores a run of the overlap experiment on the test halves that are not in its training list (as in ../results/s5mars_overlap_runs.csv).

python score_overlap.py --list seen1 --gt s5mars_test_coco.json --dt coco_instances_results.json [--out scores.csv]

--gt: COCO ground truth of all 799 test images (prep_overlap_lists.py, then prep_s5mars.py); --dt: detections on them.
Rows: h1 / h2 = test half; _vis = images with at least 10% of the frame visible in an image of the other half (one pair of frames with
at least 20 matches in ../splits/scene_links.csv), _novis = the other images. seen1 and even1 contain half 1 and are scored on half 2,
seen2 and even2 the reverse. Class means leave out classes without a test instance in the set. Needs NumPy, SciPy and pycocotools.
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "relieval"))
from relieval.matching import class_ap, load_coco, match  # noqa: E402

CLASSES = ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"]
SPLITS = os.path.join(HERE, "..", "splits")


def image_sets():
    half = {h: json.load(open(os.path.join(SPLITS, "overlap", f"test_{h}.json"))) for h in ("h1", "h2")}
    of = {f: h for h, v in half.items() for f in v}
    visible = dict.fromkeys(of, 0.0)
    for r in csv.DictReader(open(os.path.join(SPLITS, "scene_links.csv"))):
        a, b = r["image_a"], r["image_b"]
        if int(r["inliers"]) >= 20 and a in of and b in of and of[a] != of[b]:
            visible[a] = max(visible[a], float(r["share_of_a_in_b"]))
            visible[b] = max(visible[b], float(r["share_of_b_in_a"]))
    sets = dict(half)
    for h in ("h1", "h2"):
        sets[h + "_vis"] = [f for f in half[h] if visible[f] >= 0.1]
        sets[h + "_novis"] = [f for f in half[h] if visible[f] < 0.1]
    return sets


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True, choices=("clean", "seen1", "seen2", "even1", "even2"))
    ap.add_argument("--gt", required=True)
    ap.add_argument("--dt", required=True)
    ap.add_argument("--out")
    a = ap.parse_args()
    train = set(json.load(open(os.path.join(SPLITS, "overlap", a.list + ".json"))))
    gt = load_coco(a.gt)
    ids = {os.path.splitext(im["file_name"])[0]: im["id"] for im in gt.dataset["images"]}
    rows = []
    for name, files in image_sets().items():
        if train & set(files):
            continue      # this half is in the training list
        m = match(gt, a.dt, image_ids=sorted(ids[f] for f in files))
        by = dict(zip(m.names, class_ap(m)))
        v = np.array([by[c] for c in CLASSES])
        rows.append([a.list, name, len(files)] + ["%.6f" % np.nanmean(v[:n]) for n in (9, 8, 6)] + ["" if np.isnan(x) else "%.6f" % x for x in v])
        print("%-6s %-9s %3d images  mask AP %s" % tuple(rows[-1][:4]))
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerows([["training_list", "test_images", "images", "mask_AP", "mask_AP_without_hole", "mask_AP_six_frequent"] + [f"mask_AP[{c}]" for c in CLASSES]] + rows)


if __name__ == "__main__":
    main()
