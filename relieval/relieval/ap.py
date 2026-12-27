"""Per-class AP with ground-truth counts, and class-mean / rare-class / instance-weighted summaries.

COCO AP averages classes with equal weight, so a class with a dozen test instances moves the headline as much as
one with thousands. Reporting the counts, the mean without the rare classes and an instance-weighted mean shows
whether a difference rests on such a class.
"""
import numpy as np

from .matching import class_ap


def per_class_ap(matches, weights=None):
    """List of dicts (name, n_gt, n_images, ap, ap50), one per class, in percent."""
    ap, ap50 = class_ap(matches, weights), class_ap(matches, weights, iou=0.5)
    return [dict(name=n, n_gt=int(c["n_gt"].sum()), n_images=int((c["n_gt"] > 0).sum()), ap=float(a), ap50=float(b))
            for n, c, a, b in zip(matches.names, matches.classes, ap, ap50)]


def instance_weighted_ap(ap, n_gt):
    """sum_c n_c AP_c / sum_c n_c over the last axis; classes without ground truth (NaN AP) are skipped."""
    ap, n = np.asarray(ap, float), np.asarray(n_gt, float)
    ok = np.isfinite(ap)
    return np.where(ok, ap, 0.0) @ n / (ok @ n)


def summarize_ap(matches, rare=(), rare_below=None, weights=None):
    """Class-mean AP with and without rare classes, and instance-weighted AP.

    rare: names of the classes to leave out; rare_below: also leave out classes with fewer GT instances than this.
    """
    unknown = set(rare) - set(matches.names)
    if unknown:
        raise ValueError("unknown class names: %s" % sorted(unknown))
    ap, n = class_ap(matches, weights), matches.gt_counts
    drop = np.array([name in rare or (rare_below is not None and 0 < c < rare_below)
                     for name, c in zip(matches.names, n)])
    finite = np.isfinite(ap)
    kept = finite & ~drop
    return dict(class_mean=float(ap[finite].mean()) if finite.any() else float("nan"),
                class_mean_without_rare=float(ap[kept].mean()) if kept.any() else float("nan"),
                instance_weighted=float(instance_weighted_ap(ap, n)) if finite.any() else float("nan"),
                rare=[name for name, d in zip(matches.names, drop) if d], n_gt_total=int(n.sum()))
