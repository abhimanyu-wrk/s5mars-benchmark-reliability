import numpy as np
import pytest
from scipy import stats as st

from relieval import (bootstrap_class_ap, check_splits, class_ap, cluster_ids, contrast_intervals, holm, match, paired,
                      tost, two_by_two, welch)


def test_cluster_ids(gt):
    c = cluster_ids([im["file_name"] for im in gt["images"]], r"^(\d{4})M[LR]")
    assert c.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    with pytest.raises(ValueError):
        cluster_ids(["x.jpg"], r"^(\d{4})M[LR]")


@pytest.mark.parametrize("clustered", [False, True])
def test_bootstrap(gt, dts, clustered):
    models = {i: match(gt, d) for i, d in enumerate(dts)}
    c = np.repeat(np.arange(4), 3) if clustered else None
    boot = bootstrap_class_ap(models, 60, c, seed=3)
    again = bootstrap_class_ap({0: models[0]}, 60, c, seed=3)
    assert np.array_equal(boot[0], again[0], equal_nan=True)  # resamples do not depend on the set of models
    full = {k: np.nanmean(class_ap(m)) for k, m in models.items()}
    mean = {k: np.nanmean(v, 1) for k, v in boot.items()}
    r = contrast_intervals([mean[0], mean[1]], [mean[2]], [full[0], full[1]], [full[2]])
    assert r["point"] == pytest.approx((full[0] + full[1]) / 2 - full[2])
    assert r["hier_ci95"][0] <= r["hier_ci90"][0] <= r["hier_ci90"][1] <= r["hier_ci95"][1]
    same = contrast_intervals([mean[0]], [mean[0]], [full[0]], [full[0]])
    assert same["test_ci95"] == [0, 0]  # the comparison is paired in the test set


def test_bootstrap_needs_same_images(gt, dts):
    with pytest.raises(ValueError):
        bootstrap_class_ap({0: match(gt, dts[0]), 1: match(gt, dts[1], image_ids=[1, 2, 3])}, 2)


def test_welch_and_paired_match_scipy():
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 5), rng.normal(0, 2, 4)
    w, ref = welch(a, b), st.ttest_ind(a, b, equal_var=False)
    assert w["p"] == pytest.approx(ref.pvalue) and w["ci"] == pytest.approx(list(ref.confidence_interval(0.95)))
    A, B = dict(zip("abcde", a)), dict(zip("bcde", b))
    p = paired(A, B)
    assert p["seeds"] == list("bcde") and p["p"] == pytest.approx(st.ttest_rel(a[1:], b).pvalue)
    with pytest.raises(ValueError):
        paired({1: 0.0}, {2: 0.0})


def test_tost():
    w = welch([0.1, -0.1, 0.05, -0.05], [0.0, 0.1, -0.1, 0.02])
    assert tost(w, 1.0) < 0.001 and tost(w, 0.01) > 0.05
    # equivalence at margin m and level 5% is the same statement as the 90% interval lying inside (-m, m)
    q = st.t.ppf(0.95, w["df"]) * w["se"]
    edge = max(abs(w["diff"] - q), abs(w["diff"] + q))
    assert tost(w, edge) == pytest.approx(0.05)


def test_holm():
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert holm({"a": 0.5, "b": 0.9}) == {"a": 1.0, "b": 1.0}


def test_two_by_two():
    r = two_by_two([0, 1, 2], [2, 3, 4], [1, 2, 3], [4, 5, 6])  # cell means 1, 3, 2, 5
    assert r["A"]["est"] == pytest.approx(1.5) and r["B"]["est"] == pytest.approx(2.5)
    assert r["AxB"]["est"] == pytest.approx(1) and r["A"]["df"] == 8
    # with balanced cells and unit within-cell variance, SE = 1 / sqrt(3) for a main effect
    assert r["A"]["se"] == pytest.approx(1 / np.sqrt(3))
    assert r["A"]["p"] == pytest.approx(2 * st.t.sf(1.5 * np.sqrt(3), 8))


def test_overlap():
    s = {"train": ["easy/0001ML1_x.jpg", "0001ML1_x.png", "0002MR1_x.jpg", "0003MR1_x.jpg"],
         "val": ["hard\\0002MR1_x.jpg", "0004ML1_x.jpg"], "test": ["0003ML9_x.jpg", "0005ML1_x.jpg"]}
    r = check_splits(s, r"^(\d{4})M[LR]")
    assert r["splits"]["train"] == dict(entries=4, unique=3, duplicates=["0001ML1_x"])
    assert r["overlap"] == {"train & val": ["0002MR1_x"], "train & test": [], "val & test": []}
    g = r["groups"]["train & test"]
    assert g["shared"] == 1 and g["images_of_test_in_shared"] == 1 and g["in_test"] == 2
    assert r["names_without_group"] == 0
