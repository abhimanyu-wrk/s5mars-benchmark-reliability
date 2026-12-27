"""One COCO matching pass per model, stored so that AP can be recomputed for any image weighting.

COCO AP for a resampled test set equals the AP obtained by weighting every detection and every ground-truth
instance with the multiplicity of its image, because matching is done within one image. A bootstrap therefore
needs a single ``COCOeval.evaluate()`` call per model instead of one per resample.
"""
import contextlib
import io
import json
from dataclasses import dataclass

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

RECALL_GRID = np.linspace(0.0, 1.0, 101)  # COCO's 101 recall points


def _quiet():
    return contextlib.redirect_stdout(io.StringIO())


def load_coco(gt):
    """COCO object from a path, a dict in COCO format, or an existing COCO object."""
    if isinstance(gt, COCO):
        return gt
    with _quiet():
        if isinstance(gt, dict):
            coco = COCO()
            coco.dataset = gt
            coco.createIndex()
            return coco
        return COCO(str(gt))


def load_results(gt, results):
    """COCO results object from a path or a list of COCO result dicts (an empty list is allowed)."""
    if isinstance(results, COCO):
        return results
    if not isinstance(results, list):
        with open(results, encoding="utf-8") as f:
            results = json.load(f)
    gt = load_coco(gt)
    if not results:
        return load_coco({"images": gt.dataset["images"], "categories": gt.dataset["categories"], "annotations": []})
    with _quiet():
        return gt.loadRes([dict(r) for r in results])


@dataclass
class Matches:
    """Matched detections of one model.

    image_ids: sorted image ids; positions in this list index every per-image array.
    names: class names in category-id order.
    iou_thrs: (T,) IoU thresholds.
    classes: one dict per class with, for the N kept detections in descending score order,
        score (N,), image (N,) image positions, tp (T, N) and ignored (T, N) booleans,
        and n_gt (n_images,), the number of non-ignored ground-truth instances per image.
    """
    image_ids: list
    names: list
    iou_thrs: np.ndarray
    classes: list

    @property
    def gt_counts(self):
        """Non-crowd ground-truth instances per class, as counted by COCO AP."""
        return np.array([int(c["n_gt"].sum()) for c in self.classes])


def match(gt, results, iou_type="segm", max_dets=100, image_ids=None):
    """Run COCO matching once and return :class:`Matches` (area range 'all')."""
    gt = load_coco(gt)
    dt = load_results(gt, results)
    with _quiet():
        ev = COCOeval(gt, dt, iou_type)
        if image_ids is not None:
            ev.params.imgIds = list(image_ids)
        ev.params.maxDets = [int(max_dets)]
        ev.params.areaRng = [ev.params.areaRng[0]]
        ev.params.areaRngLbl = ["all"]
        ev.evaluate()
    ids = list(ev.params.imgIds)  # sorted and unique after evaluate()
    n_img, n_thr = len(ids), len(ev.params.iouThrs)
    classes = []
    for k in range(len(ev.params.catIds)):
        score, image, tp, ign = [], [], [], []
        n_gt = np.zeros(n_img)
        for i in range(n_img):
            e = ev.evalImgs[k * n_img + i]
            if e is None:
                continue
            n_gt[i] = np.count_nonzero(np.logical_not(e["gtIgnore"]))
            s = np.asarray(e["dtScores"], float)
            if len(s):
                score.append(s)
                image.append(np.full(len(s), i))
                tp.append(np.asarray(e["dtMatches"]) > 0)
                ign.append(np.asarray(e["dtIgnore"]).astype(bool))
        if score:
            score, image = np.concatenate(score), np.concatenate(image)
            tp, ign = np.concatenate(tp, 1), np.concatenate(ign, 1)
            order = np.argsort(-score, kind="mergesort")  # same tie-breaking as COCOeval.accumulate
            score, image, tp, ign = score[order], image[order], tp[:, order], ign[:, order]
        else:
            score, image = np.zeros(0), np.zeros(0, int)
            tp = ign = np.zeros((n_thr, 0), bool)
        classes.append(dict(score=score, image=image, tp=tp, ignored=ign, n_gt=n_gt))
    names = [gt.cats[c]["name"] for c in ev.params.catIds]
    return Matches(ids, names, np.asarray(ev.params.iouThrs), classes)


def class_ap(matches, weights=None, iou=None):
    """Per-class COCO AP in percent (NaN for classes without ground truth).

    weights: optional (n_images,) image weights; integer multiplicities reproduce COCO AP on the duplicated set.
    iou: None for the mean over all IoU thresholds, or one threshold such as 0.5.
    """
    w = np.ones(len(matches.image_ids)) if weights is None else np.asarray(weights, float)
    if len(w) != len(matches.image_ids):
        raise ValueError("weights must have one entry per image (%d)" % len(matches.image_ids))
    rows = slice(None)
    if iou is not None:
        hit = np.flatnonzero(np.isclose(matches.iou_thrs, iou))
        if len(hit) == 0:
            raise ValueError("IoU threshold %s was not evaluated" % iou)
        rows = hit[:1]
    out = np.full(len(matches.classes), np.nan)
    for k, c in enumerate(matches.classes):
        n_gt = float(c["n_gt"] @ w)
        if n_gt == 0:
            continue
        keep = ~c["ignored"][rows]
        hit = c["tp"][rows] & keep
        wd = w[c["image"]]
        tp = np.cumsum(hit * wd, 1)
        fp = np.cumsum((keep & ~hit) * wd, 1)
        recall = tp / n_gt
        precision = tp / (tp + fp + np.spacing(1))
        precision = np.maximum.accumulate(precision[:, ::-1], 1)[:, ::-1]
        q = np.zeros((len(tp), len(RECALL_GRID)))
        for t in range(len(tp)):
            pos = np.searchsorted(recall[t], RECALL_GRID, side="left")
            ok = pos < recall.shape[1]
            q[t, ok] = precision[t, pos[ok]]
        out[k] = 100.0 * q.mean()
    return out
