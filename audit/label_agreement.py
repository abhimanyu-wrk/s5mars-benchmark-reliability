#!/usr/bin/env python3
"""Compare the labels of the same ground in two overlapping frames of one sequence.

  python label_agreement.py --data S5Mars_data --work work [--pairs 1500] [--workers 5] [--class-margin 0]

Needs the output folder of match_scenes.py. Prints pixel agreement and the share of instances that are repeated with IoU >= 0.5,
with 95% intervals from a bootstrap over sequences. Writes work/label_agreement.json.
"""
import argparse
import csv
import json
import os
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

import match_scenes as M
from s5mars_io import CLASSES, Data, instances, parse

_D, _K = None, 0


def _init(data, folder, margin=0):
    global _D, _K
    _K = margin
    M._init_features(folder)
    _D = Data(data)


def near_boundary(l, k):
    """Pixels within k pixels of a change of label (unlabeled counts as a label)."""
    n = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
    return cv2.dilate(l, n) != cv2.erode(l, n)


def compare(t):
    """Register frame b to frame a (homography) -> 10 x 10 pixel confusion matrix (0 = unlabeled) and one row per instance of a:
    class, area, best IoU with an instance of the same class, best IoU with any instance."""
    i, j, a, b = t
    p, q = M.mutual_matches(i, j, ratio=None)
    H, inl = cv2.findHomography(q, p, cv2.RANSAC, 2.0, maxIters=5000)
    if H is None or inl.sum() < 40:
        return None
    la, lb = _D.labels(a), _D.labels(b)
    fa, fb = la.shape[1] / M._X[i][2][1], lb.shape[1] / M._X[j][2][1]
    Hf = np.diag([fa, fa, 1]) @ H @ np.diag([1 / fb, 1 / fb, 1])
    size = la.shape[::-1]
    wb = cv2.warpPerspective(lb, Hf, size, flags=cv2.INTER_NEAREST)
    seen = cv2.warpPerspective(np.ones_like(lb), Hf, size, flags=cv2.INTER_NEAREST)
    seen = cv2.erode(np.pad(seen, 1), np.ones((17, 17)))[1:-1, 1:-1] > 0  # drop an 8-px border of the shared area
    use = seen & ~near_boundary(la, _K) & ~near_boundary(wb, _K) if _K else seen  # pixel counts only, not instances
    C = np.bincount(la[use].astype(int) * 10 + wb[use], minlength=100).reshape(10, 10)
    other, rows = instances(wb), []
    iou = lambda m, n: (m & n).sum() / (m | n).sum()
    for c, m in instances(la):
        if (m & ~seen).any():
            continue  # only instances that lie completely inside the shared area
        v = [(cc == c, iou(m, n)) for cc, n in other]
        rows.append((c - 1, int(m.sum()), max([x for s, x in v if s] or [0]), max([x for _, x in v] or [0])))
    return C, rows, parse(a)["sequence"]


def summary(C, R):
    """C: summed confusion matrix; R: per-class counts (9 x 3: instances, repeated same class, repeated any class)."""
    L, S = C[1:, 1:], C + C.T
    rock = S[6, 1:].sum()
    n = R.sum(0)
    return dict(pixel_agreement=np.trace(L) / L.sum(), rock_labeled_rock=S[6, 6] / rock, rock_labeled_bedrock=S[6, 5] / rock,
                instances_repeated_same_class=n[1] / n[0], instances_repeated_any_class=n[2] / n[0])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--pairs", type=int, default=1500)
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--class-margin", type=int, default=0, help="leave out pixels this close to a class boundary in either label map")
    a = ap.parse_args()
    folder = os.path.join(a.work, "features")
    ix = {str(n): i for i, n in enumerate(np.load(os.path.join(folder, "names.npy")))}
    T = []
    with open(os.path.join(a.work, "links.csv"), newline="") as f:
        for r in csv.DictReader(f):
            x, y = r["image_a"], r["image_b"]
            if (int(r["inliers"]) >= 50 and min(float(r["share_of_a_in_b"]), float(r["share_of_b_in_a"])) >= .2
                    and abs(float(r["scale"]) - 1) < .1 and parse(x)["sequence"] == parse(y)["sequence"]):
                T.append((ix[x], ix[y], x, y))
    print(f"{len(T)} eligible pairs")
    T = [T[k] for k in np.random.default_rng(3).permutation(len(T))[:a.pairs]]
    with Pool(a.workers, _init, (a.data, folder, a.class_margin)) as p:
        out = [r for r in p.imap(compare, T, 10) if r]
    seq = sorted({r[2] for r in out})
    C, R = np.zeros((len(seq), 10, 10)), np.zeros((len(seq), 9, 3))
    for c, rows, s in out:
        k = seq.index(s)
        C[k] += c
        for cl, _, same, anyc in rows:
            R[k, cl] += [1, same >= .5, anyc >= .5]
    rng, full = np.random.default_rng(4), summary(C.sum(0), R.sum(0))
    with np.errstate(invalid="ignore", divide="ignore"):
        B = [summary(np.tensordot(w, C, 1), np.tensordot(w, R, 1)) for w in
             (np.bincount(rng.integers(0, len(seq), len(seq)), minlength=len(seq)).astype(float) for _ in range(2000))]
    res = dict(pairs=len(out), sequences=len(seq), instances=dict(zip(CLASSES, R.sum(0)[:, 0].astype(int).tolist())))
    for k, v in full.items():
        res[k] = [float(v), *np.nanpercentile([b[k] for b in B], [2.5, 97.5]).tolist()]
        print(f"{k:32s} {100 * v:5.1f}%  [{100 * res[k][1]:.1f}, {100 * res[k][2]:.1f}]")
    with open(os.path.join(a.work, "label_agreement.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
