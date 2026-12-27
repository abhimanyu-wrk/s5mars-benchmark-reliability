#!/usr/bin/env python3
"""Find pairs of images that show the same ground.

  python match_scenes.py --data S5Mars_data --out work [--limit-sols 45 60] [--workers 6]

Steps: (1) local features at 512 px width, (2) candidate pairs, (3) verification with a similarity transform.
Writes work/links.csv (every candidate pair with >= 12 inliers) and work/features/*.npy. See README.md for the method.
"""
import argparse
import csv
import os
import time
from multiprocessing import Pool

os.environ.setdefault("OMP_NUM_THREADS", "1")
import cv2
import numpy as np

from s5mars_io import Data, parse

WIDTH, N_FEATURES = 512, 600
RATIO, RANSAC_PX, MIN_INLIERS = 0.8, 4.0, 12
_D = _X = None


# ---------- 1. features
def _init_data(path):
    global _D
    cv2.setNumThreads(1)
    _D = Data(path)


def describe(name):
    """RootSIFT keypoints of the image reduced to 512 px width, 64 x 64 thumbnail, and two 64-bit perceptual hashes."""
    im = _D.image(name, cv2.IMREAD_REDUCED_COLOR_2)
    im = cv2.resize(im, (WIDTH, int(round(im.shape[0] * WIDTH / im.shape[1]))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    d = cv2.dct(cv2.resize(g, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))[:8, :8].ravel()
    t = cv2.resize(g, (9, 8), interpolation=cv2.INTER_AREA).astype(int)
    thumb = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
    kp, de = cv2.SIFT_create(N_FEATURES, contrastThreshold=0.01).detectAndCompute(g, None)
    if de is None:
        xy, de = np.zeros((0, 2), np.float32), np.zeros((0, 128), np.uint8)
    else:
        xy = np.float32([k.pt for k in kp])[:N_FEATURES]
        de = np.sqrt(de / np.maximum(de.sum(1, keepdims=True), 1e-6))[:N_FEATURES]
        de = np.uint8(np.round(de * 255))
    return xy, de, g.shape, thumb, (d > np.median(d[1:])), (t[:, 1:] > t[:, :-1]).ravel()


# ---------- 2. candidates
def candidates(names, thumb, phash, dhash):
    """All pairs at most 3 sols apart, plus pairs that look alike (thumbnail correlation >= 0.90 or among the 10 highest of an
    image, or a Hamming distance <= 10 of either hash)."""
    sol = np.array([parse(n)["sol"] for n in names])
    T = thumb.reshape(len(names), -1).astype(np.float32)
    T -= T.mean(1, keepdims=True)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-6
    C = T @ T.T
    np.fill_diagonal(C, -1)
    ham = lambda b: b.sum(1)[:, None] + b.sum(1)[None] - 2 * b @ b.T
    K = (np.abs(sol[:, None] - sol[None]) <= 3) | (C >= 0.90)
    K |= (ham(phash.astype(np.float32)) <= 10) | (ham(dhash.astype(np.float32)) <= 10)
    k = min(10, len(names) - 1)
    K[np.arange(len(names))[:, None], np.argpartition(-C, k - 1, axis=1)[:, :k]] = True
    return K | K.T


def vlad_neighbors(de, off, tested, k=30, words=64):
    """k nearest untested images by a VLAD global descriptor (signed square root, L2), at any sol distance."""
    n = len(off) - 1
    rng = np.random.default_rng(0)
    s = np.float32(de[np.sort(rng.choice(len(de), min(len(de), 100000), False))]) / 255
    cv2.setRNGSeed(0)
    W = cv2.kmeans(s, words, None, (3, 30, 1e-4), 1, cv2.KMEANS_PP_CENTERS)[2]
    V = np.zeros((n, words * 128), np.float32)
    for i in range(n):
        d = np.float32(de[off[i]:off[i + 1]]) / 255
        if len(d) == 0:
            continue
        a = ((W ** 2).sum(1) - 2 * d @ W.T).argmin(1)
        v = np.zeros((words, 128), np.float32)
        np.add.at(v, a, d - W[a])
        v /= np.linalg.norm(v, axis=1, keepdims=True) + 1e-9
        v = np.sign(v) * np.sqrt(np.abs(v))
        V[i] = v.ravel() / (np.linalg.norm(v) + 1e-9)
    C = V @ V.T
    np.fill_diagonal(C, -2)
    C[tested] = -2
    k = min(k, n - 1)
    top = np.argpartition(-C, k - 1, axis=1)[:, :k]
    P = np.stack([np.repeat(np.arange(n), k), top.ravel()], 1)
    P = P[C[P[:, 0], P[:, 1]] > -2]
    return np.unique(np.sort(P, 1), axis=0)


# ---------- 3. verification
def _init_features(folder):
    global _X
    cv2.setNumThreads(1)
    xy, de = (np.load(os.path.join(folder, f + ".npy"), mmap_mode="r") for f in ("xy", "de"))
    off, shape = np.load(os.path.join(folder, "off.npy")), np.load(os.path.join(folder, "shape.npy"))
    _X = [(xy[a:b], de[a:b], s) for a, b, s in zip(off[:-1], off[1:], shape.tolist())]


def mutual_matches(i, j, ratio=RATIO):
    """Mutual nearest neighbors of the RootSIFT descriptors; ratio=None skips the ratio test."""
    (xa, da, _), (xb, db, _) = _X[i], _X[j]
    A, B = (d.astype(np.float32) for d in (da, db))
    A /= np.linalg.norm(A, axis=1, keepdims=True) + 1e-6
    B /= np.linalg.norm(B, axis=1, keepdims=True) + 1e-6
    S = A @ B.T
    k, r, back = S.argmax(1), np.arange(len(A)), S.argmax(0)
    ok = back[k] == r
    if ratio is not None:
        s1 = S[r, k]
        S[r, k] = -1
        ok &= np.sqrt(np.maximum(2 - 2 * s1, 0)) < ratio * np.sqrt(np.maximum(2 - 2 * S.max(1), 1e-9))
    return xa[ok], xb[k[ok]]


def verify(i, j):
    """-> inliers, share of frame i visible in j, share of j visible in i, scale i -> j, 2 x 3 transform (512-px frames)."""
    none = (0, 0., 0., 0., np.zeros(6))
    if len(_X[i][0]) < 15 or len(_X[j][0]) < 15:
        return none
    p, q = mutual_matches(i, j)
    if len(p) < MIN_INLIERS:
        return none
    cv2.setRNGSeed(1)
    M, inl = cv2.estimateAffinePartial2D(p, q, method=cv2.RANSAC, ransacReprojThreshold=RANSAC_PX, maxIters=2000, confidence=0.999)
    if M is None:
        return none
    s = float(np.hypot(M[0, 0], M[1, 0]))
    if not 0.15 < s < 7:
        return none
    (ha, wa), (hb, wb) = _X[i][2], _X[j][2]
    corners = np.float32([[0, 0], [wa, 0], [wa, ha], [0, ha]]) @ M[:, :2].T.astype(np.float32) + M[:, 2].astype(np.float32)
    area = cv2.intersectConvexConvex(np.float32(corners), np.float32([[0, 0], [wb, 0], [wb, hb], [0, hb]]))[0]
    return int(inl.sum()), area / (wa * ha * s * s), area / (wb * hb), s, M.ravel()


def _verify_chunk(P):
    return [verify(int(i), int(j)) for i, j in P]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", required=True, help="S5Mars_data folder or the dataset zip")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit-sols", type=int, nargs=2, metavar=("FIRST", "LAST"), help="use only images of these sols (quick test)")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    t0, names = time.time(), Data(a.data).names()
    if a.limit_sols:
        names = [n for n in names if a.limit_sols[0] <= parse(n)["sol"] <= a.limit_sols[1]]
    folder = os.path.join(a.out, "features")
    os.makedirs(folder, exist_ok=True)
    with Pool(a.workers, _init_data, (a.data,)) as p:
        R = p.map(describe, names, 16)
    off = np.cumsum([0] + [len(r[0]) for r in R])
    for f, v in (("xy", np.concatenate([r[0].reshape(-1, 2) for r in R])), ("de", np.concatenate([r[1].reshape(-1, 128) for r in R])),
                 ("off", off), ("shape", np.array([r[2] for r in R])), ("names", np.array(names))):
        np.save(os.path.join(folder, f + ".npy"), v)
    print(f"{len(names)} images described, {time.time() - t0:.0f} s", flush=True)
    K = candidates(names, *(np.stack([r[c] for r in R]) for c in (3, 4, 5)))
    P = np.stack(np.nonzero(np.triu(K, 1)), 1)
    P = np.concatenate([P, vlad_neighbors(np.load(os.path.join(folder, "de.npy"), mmap_mode="r"), off, K)])
    del R, K
    print(f"{len(P)} candidate pairs", flush=True)
    with Pool(a.workers, _init_features, (folder,)) as p:
        V = [v for c in p.imap(_verify_chunk, np.array_split(P, len(P) // 400 + 1)) for v in c]
    n = 0
    with open(os.path.join(a.out, "links.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_a", "image_b", "inliers", "share_of_a_in_b", "share_of_b_in_a", "scale"] + [f"m{r}{c}" for r in (0, 1) for c in (0, 1, 2)])
        for (i, j), v in zip(P, V):
            if v[0] >= MIN_INLIERS:
                w.writerow([names[i], names[j], v[0], f"{v[1]:.4f}", f"{v[2]:.4f}", f"{v[3]:.4f}"] + [f"{x:.6g}" for x in v[4]])
                n += 1
    print(f"{n} pairs with at least {MIN_INLIERS} inliers, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
