"""Tiny synthetic COCO data: 12 images of 40 x 40 px, 3 classes (one rare), three 'seeds' of noisy detections."""
import json

import numpy as np
import pytest
from pycocotools import mask as mask_util

SIZE = 40


def rle(m):
    r = mask_util.encode(np.asfortranarray(m.astype(np.uint8)))
    r["counts"] = r["counts"].decode("ascii")
    return r


def rect(x, y, w, h):
    m = np.zeros((SIZE, SIZE), bool)
    m[y:y + h, x:x + w] = True
    return m


def annotation(i, image, cat, m, crowd=0):
    r = rle(m)
    return dict(id=i, image_id=image, category_id=cat, segmentation=r, area=float(m.sum()),
                bbox=[float(v) for v in mask_util.toBbox(r)], iscrowd=crowd)


def detection(image, cat, m, score):
    r = rle(m)
    return dict(image_id=image, category_id=cat, segmentation=r, score=float(score),
                bbox=[float(v) for v in mask_util.toBbox(r)])


def make_gt(rng, n_images=12):
    images, anns = [], []
    for i in range(1, n_images + 1):
        images.append(dict(id=i, file_name="easy/%04dML%04d.jpg" % (100 + (i - 1) // 3, i), width=SIZE, height=SIZE))
        cats = [1, 1, 2] + ([3] if i in (2, 7) else [])
        for n, c in enumerate(cats):
            x, y = (n % 2) * 20 + rng.integers(0, 4), (n // 2) * 20 + rng.integers(0, 4)
            anns.append(annotation(len(anns) + 1, i, c, rect(x, y, rng.integers(8, 15), rng.integers(8, 15))))
    return dict(images=images, annotations=anns, categories=[dict(id=1, name="rock"), dict(id=2, name="sand"),
                                                             dict(id=3, name="hole")])


def make_dt(gt, rng, drop=0.15, noise=3):
    out = []
    for a in gt["annotations"]:
        if rng.random() < drop:
            continue
        x, y, w, h = (int(v) for v in a["bbox"])
        dx, dy = rng.integers(-noise, noise + 1, 2)
        m = rect(max(0, x + dx), max(0, y + dy), w, h)
        out.append(detection(a["image_id"], a["category_id"], m, rng.uniform(0.3, 1)))
        if rng.random() < 0.4:  # false positive
            out.append(detection(a["image_id"], int(rng.integers(1, 4)), rect(28, 28, 9, 9), rng.uniform(0.05, 0.7)))
    return out


@pytest.fixture(scope="session")
def gt():
    return make_gt(np.random.default_rng(0))


@pytest.fixture(scope="session")
def dts(gt):
    return [make_dt(gt, np.random.default_rng(s)) for s in (1, 2, 3)]


@pytest.fixture(scope="session")
def files(gt, dts, tmp_path_factory):
    d = tmp_path_factory.mktemp("coco")
    json.dump(gt, open(d / "gt.json", "w"))
    for i, r in enumerate(dts):
        json.dump(r, open(d / ("dt%d.json" % i), "w"))
    return d
