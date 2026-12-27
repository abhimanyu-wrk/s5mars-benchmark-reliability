"""Detection expected calibration error (D-ECE, Kuppers et al. 2020) from COCO matches."""
import numpy as np


def detection_ece(matches, iou=0.5, min_score=0.0, bins=10):
    """D-ECE in percent over equal-width score bins on [min_score, 1], pooled over classes.

    A detection counts as correct if it matches a ground-truth mask at the given IoU; detections matched to
    crowd / ignored ground truth are left out. Returns ece, n, precision, mean_confidence and the bin table
    (mean confidence, precision, count).
    """
    hit = np.flatnonzero(np.isclose(matches.iou_thrs, iou))
    if len(hit) == 0:
        raise ValueError("IoU threshold %s was not evaluated" % iou)
    t = hit[0]
    keep = [~c["ignored"][t] & (c["score"] >= min_score) for c in matches.classes]
    s = np.concatenate([c["score"][k] for c, k in zip(matches.classes, keep)])
    y = np.concatenate([c["tp"][t][k] for c, k in zip(matches.classes, keep)]).astype(float)
    if len(s) == 0:
        return dict(ece=float("nan"), n=0, precision=float("nan"), mean_confidence=float("nan"), curve=[])
    b = np.clip(np.digitize(s, np.linspace(min_score, 1.0, bins + 1)) - 1, 0, bins - 1)
    ece, curve = 0.0, []
    for i in range(bins):
        m = b == i
        if m.any():
            ece += m.mean() * abs(y[m].mean() - s[m].mean())
            curve.append((float(s[m].mean()), float(y[m].mean()), int(m.sum())))
    return dict(ece=100.0 * float(ece), n=len(s), precision=100.0 * float(y.mean()),
                mean_confidence=100.0 * float(s.mean()), curve=curve)
