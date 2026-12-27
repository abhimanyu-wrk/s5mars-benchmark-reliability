"""Semantic maps from instance-segmentation outputs, without and with a score threshold.

The query-marginal map assigns pixel x to argmax_c sum_q p[q, c] * M_q(x) (MaskFormer-style semantic inference).
It needs no score threshold, so it separates mask quality from score calibration; the thresholded map
(``rasterize``) mixes the two and changes with tau.
"""
import numpy as np
from pycocotools import mask as mask_util


def query_marginal(class_probs, mask_probs):
    """Exact form. class_probs: (Q, C); mask_probs: (Q, H, W) in [0, 1]. Returns an (H, W) class-index map."""
    return np.einsum("qc,qhw->chw", np.asarray(class_probs, float), np.asarray(mask_probs, float)).argmax(0)


def query_marginal_from_instances(scores, classes, masks, n_classes, ignore=255):
    """The same sum over saved instances: argmax_c sum_{i: class_i = c} score_i * mask_i(x).

    This is what COCO result files allow. It approximates ``query_marginal`` because result files hold binary masks
    and only the top-scoring (query, class) pairs. Pixels covered by no mask get ``ignore``.
    """
    masks = np.asarray(masks)
    acc = np.zeros((n_classes,) + masks.shape[1:])
    for s, c, m in zip(scores, classes, masks):
        acc[int(c)] += float(s) * m
    out = acc.argmax(0)
    out[acc.max(0) <= 0] = ignore
    return out


def rasterize(scores, classes, masks, tau, ignore=255):
    """Paint the masks with score >= tau in ascending score order (the highest score wins a pixel)."""
    masks = np.asarray(masks).astype(bool)
    out = np.full(masks.shape[1:], ignore, int)
    for i in np.argsort(scores, kind="stable"):
        if scores[i] >= tau:
            out[masks[i]] = int(classes[i])
    return out


def decode_instances(results, cat_to_index):
    """(scores, class indices, masks) of the COCO results of one image."""
    return (np.array([r["score"] for r in results], float),
            np.array([cat_to_index[r["category_id"]] for r in results], int),
            np.stack([mask_util.decode(r["segmentation"]) for r in results]))


def confusion_counts(pred, label, n_classes, ignore=255):
    """(C, 2) intersection / union pixel counts of one image over labeled pixels; sum them over images."""
    pred, label = np.asarray(pred), np.asarray(label)
    valid = label != ignore
    out = np.zeros((n_classes, 2), np.int64)
    for c in range(n_classes):
        g, p = (label == c) & valid, (pred == c) & valid
        out[c] = (g & p).sum(), (g | p).sum()
    return out


def mean_iou(counts):
    """(mIoU, per-class IoU) in percent from summed counts; classes with an empty union are NaN and skipped."""
    counts = np.asarray(counts, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        iou = np.where(counts[:, 1] > 0, 100.0 * counts[:, 0] / counts[:, 1], np.nan)
    return float(np.nanmean(iou)), iou
