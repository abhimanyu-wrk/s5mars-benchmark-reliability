#!/usr/bin/env python3
"""How much of each test (or validation) frame is visible in a training frame?

  python visible_fraction.py --links work/links.csv --data S5Mars_data [--lists FOLDER] [--query test] [--reference train]

Counts the query images for which at least 10, 25, 50, 75 or 90% of the frame lies inside a SINGLE reference frame, for several
inlier thresholds. The paper uses 20. An image that is itself in the reference list counts as fully visible.
"""
import argparse
import csv
from collections import defaultdict

from s5mars_io import Data


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--links", required=True)
    ap.add_argument("--data", help="dataset folder or zip, for the published lists")
    ap.add_argument("--lists", help="folder with train.json, val.json, test.json to use instead")
    ap.add_argument("--query", default="test")
    ap.add_argument("--reference", default="train")
    ap.add_argument("--csv", help="also write the largest visible share per query image (20 inliers)")
    a = ap.parse_args()
    if not (a.data or a.lists):
        ap.error("give --data or --lists")
    L = Data(a.data or ".").lists(a.lists)
    Q, R = sorted(set(L[a.query])), set(L[a.reference])
    qs = set(Q)
    links = defaultdict(list)
    with open(a.links, newline="") as f:
        for r in csv.DictReader(f):
            for x, y, s in ((r["image_a"], r["image_b"], r["share_of_a_in_b"]), (r["image_b"], r["image_a"], r["share_of_b_in_a"])):
                if x in qs and y in R:
                    links[x].append((int(r["inliers"]), float(s), y))
    print(f"{len(Q)} {a.query} images, {len(qs & R)} of them also in {a.reference}")
    print("inliers  " + "  ".join(f">={t:.0%}" for t in (.1, .25, .5, .75, .9)))
    for m in (12, 20, 30, 50):
        best = {q: 1. if q in R else max([s for n, s, _ in links[q] if n >= m] or [0.]) for q in Q}
        print(f"{m:>7}  " + "  ".join(f"{sum(b >= t for b in best.values()):>5}" for t in (.1, .25, .5, .75, .9)))
        if m == 20 and a.csv:
            with open(a.csv, "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["image", "largest_visible_share"])
                w.writerows((q, f"{b:.4f}") for q, b in best.items())


if __name__ == "__main__":
    main()
