"""Void-aware AP: clip predictions to the labeled pixels before COCO scoring.

In sparsely labeled images a correct mask that extends into unlabeled terrain has a low IoU with the labeled
instance. Clipping every predicted mask to the labeled pixels removes that penalty; the ground truth needs no
change because it only covers labeled pixels. Predictions that keep fewer than ``min_area`` pixels are dropped.
"""
import os

import numpy as np
from pycocotools import mask as mask_util

from .matching import load_coco


def labeled_from_png(label_dir, ignore=(0, 255), suffix=".png"):
    """Labeled-pixel lookup from semantic label PNGs: <label_dir>/<file_name without extension><suffix>.

    Falls back to the base name if the sub-folder of file_name does not exist under label_dir.
    """
    import cv2  # optional dependency, only needed to read label maps

    def lookup(image):
        stem = os.path.splitext(image["file_name"])[0]
        for cand in (stem, os.path.basename(stem)):
            path = os.path.join(label_dir, cand + suffix)
            if os.path.exists(path):
                m = cv2.imread(path, cv2.IMREAD_UNCHANGED)
                m = m[:, :, 0] if m.ndim == 3 else m
                return ~np.isin(m, ignore)
        return None
    return lookup


def labeled_from_gt(gt):
    """Labeled-pixel lookup for datasets without label maps: the union of all ground-truth masks of the image."""
    gt = load_coco(gt)

    def lookup(image):
        out = np.zeros((image["height"], image["width"]), bool)
        for a in gt.imgToAnns.get(image["id"], []):
            out |= gt.annToMask(a).astype(bool)
        return out
    return lookup


def clip_predictions(gt, results, labeled, min_area=1):
    """Clip COCO segmentation results to labeled pixels; boxes are recomputed from the clipped masks.

    labeled: function(image record) -> boolean (H, W) array, or None if the image has no label map.
    Returns (clipped results, dict(kept, dropped_small, no_label_map)). Clip once, then call ``match`` as usual.
    """
    gt = load_coco(gt)
    cache, out, info = {}, [], dict(kept=0, dropped_small=0, no_label_map=0)
    for r in results:
        i = r["image_id"]
        if i not in cache:
            m = labeled(gt.imgs[i])
            cache[i] = None if m is None else mask_util.encode(np.asfortranarray(np.asarray(m, bool).astype(np.uint8)))
        if cache[i] is None:
            info["no_label_map"] += 1
            continue
        rle = mask_util.merge([r["segmentation"], cache[i]], intersect=True)  # intersection without decoding
        if int(mask_util.area(rle)) < max(1, min_area):
            info["dropped_small"] += 1
            continue
        box = [float(v) for v in mask_util.toBbox(rle)]
        rle["counts"] = rle["counts"].decode("ascii")
        out.append(dict(r, segmentation=rle, bbox=box))
        info["kept"] += 1
    return out, info
