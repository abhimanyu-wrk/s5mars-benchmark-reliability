"""Bootstrap intervals for AP differences between groups of training seeds.

Three sources of variation can be resampled: test images, clusters of test images (for rover data: the sol, i.e.
acquisition day), and training seeds. All models share each test resample, so the comparison stays paired in the
test set. The hierarchical interval resamples seeds within each group on top of each test resample.
"""
import re
import warnings

import numpy as np

from .matching import class_ap


def cluster_ids(names, pattern):
    """Integer cluster index per name from the first regex group, e.g. r'^(\\d{4})M[LR]' for the Mastcam sol."""
    keys = []
    for n in names:
        m = re.search(pattern, n.replace("\\", "/").rsplit("/", 1)[-1])
        if m is None:
            raise ValueError("cluster pattern %r does not match %r" % (pattern, n))
        keys.append(m.group(1) if m.groups() else m.group(0))
    return np.unique(keys, return_inverse=True)[1]


def bootstrap_class_ap(models, n_boot=2000, clusters=None, seed=0):
    """Per-class AP of every model on the same test resamples.

    models: {name: Matches} evaluated on the same images; clusters: optional (n_images,) cluster index.
    Returns {name: (n_boot, n_classes) array}; NaN where a resample holds no instance of a class.
    """
    first = next(iter(models.values()))
    if any(m.image_ids != first.image_ids for m in models.values()):
        raise ValueError("all models must be evaluated on the same images")
    n = len(first.image_ids)
    rng = np.random.default_rng(seed)
    out = {k: np.full((n_boot, len(first.names)), np.nan) for k in models}
    for b in range(n_boot):
        if clusters is None:
            w = rng.multinomial(n, np.full(n, 1.0 / n)).astype(float)
        else:
            c = int(np.max(clusters)) + 1
            w = np.bincount(rng.integers(0, c, c), minlength=c).astype(float)[clusters]
        for k, m in models.items():
            out[k][b] = class_ap(m, w)
    return out


def contrast_intervals(boot_a, boot_b, full_a, full_b, rng=None, levels=(95, 90)):
    """Percentile intervals for mean(A) - mean(B) of a scalar metric.

    boot_a, boot_b: (n_seeds, n_boot) metric per seed on shared test resamples; full_a, full_b: (n_seeds,) metric
    on the full test set. Returns the point estimate and 'test' (test set only), 'seed' (seeds only) and 'hier'
    (both) intervals.
    """
    rng = np.random.default_rng(1) if rng is None else rng
    A, B = np.atleast_2d(np.asarray(boot_a, float)), np.atleast_2d(np.asarray(boot_b, float))
    fa, fb = np.asarray(full_a, float), np.asarray(full_b, float)
    n_boot = A.shape[1]
    hier, seed = np.full(n_boot, np.nan), np.zeros(n_boot)
    with warnings.catch_warnings():  # a resample without any instance of a class is NaN and is left out below
        warnings.filterwarnings("ignore", "Mean of empty slice", RuntimeWarning)
        for i in range(n_boot):
            sa, sb = rng.integers(0, len(A), len(A)), rng.integers(0, len(B), len(B))
            hier[i] = np.nanmean(A[sa, i]) - np.nanmean(B[sb, i])
            seed[i] = fa[sa].mean() - fb[sb].mean()
        test = np.nanmean(A, 0) - np.nanmean(B, 0)
    res = dict(point=float(fa.mean() - fb.mean()), n_boot=n_boot, n_a=len(A), n_b=len(B))
    for kind, d in (("test", test), ("seed", seed), ("hier", hier)):
        d = d[np.isfinite(d)]
        for lv in levels:
            res["%s_ci%g" % (kind, lv)] = np.percentile(d, [50 - lv / 2, 50 + lv / 2]).tolist() if len(d) else [np.nan] * 2
    return res
