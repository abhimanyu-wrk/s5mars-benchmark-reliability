import cv2
import numpy as np
import pytest

from conftest import SIZE, annotation, detection, rect
from relieval import (clip_predictions, confusion_counts, detection_ece, labeled_from_gt, labeled_from_png, match,
                      mean_iou, query_marginal, query_marginal_from_instances, rasterize, summarize_ap)


def sparse_case():
    """One labeled 10 x 20 instance; the prediction continues for 20 px into unlabeled terrain."""
    g = dict(images=[dict(id=1, file_name="easy/a.jpg", width=SIZE, height=SIZE)],
             categories=[dict(id=1, name="soil")], annotations=[annotation(1, 1, 1, rect(0, 0, 10, 20))])
    return g, [detection(1, 1, rect(0, 0, 10, 40), 0.9), detection(1, 1, rect(30, 30, 5, 5), 0.95)]


def test_void_clipping_restores_ap(tmp_path):
    g, dt = sparse_case()
    assert summarize_ap(match(g, dt))["class_mean"] < 15  # IoU 0.5 and a false positive ranked first
    clipped, info = clip_predictions(g, dt, labeled_from_gt(g))
    assert info == dict(kept=1, dropped_small=1, no_label_map=0)
    assert clipped[0]["bbox"] == [0, 0, 10, 20]
    assert summarize_ap(match(g, clipped))["class_mean"] == pytest.approx(100)
    assert dt[0]["bbox"][3] == 40  # the input is not modified

    (tmp_path / "easy").mkdir()
    cv2.imwrite(str(tmp_path / "easy" / "a.png"), rect(0, 0, 10, 20).astype(np.uint8) * 3)
    from_png, _ = clip_predictions(g, dt, labeled_from_png(str(tmp_path)))
    assert from_png == clipped


def test_void_missing_label_map_is_reported(tmp_path):
    g, dt = sparse_case()
    out, info = clip_predictions(g, dt, labeled_from_png(str(tmp_path)))
    assert out == [] and info["no_label_map"] == 2


def test_query_marginal_sums_over_queries():
    # two weak queries of class 1 outvote one stronger query of class 0; thresholding at 0.5 keeps class 0 only
    p = np.array([[0.6, 0.1], [0.1, 0.4], [0.1, 0.4]])
    masks = np.ones((3, 4, 4))
    masks[:, :, 3] = 0
    masks[0, :, 3] = 1
    m = query_marginal(p, masks)
    assert (m[:, :3] == 1).all() and (m[:, 3] == 0).all()
    inst = query_marginal_from_instances([0.6, 0.4, 0.4], [0, 1, 1], masks, 2)
    assert (inst == m).all()
    assert (rasterize([0.6, 0.4, 0.4], [0, 1, 1], masks, 0.5) == 0).all()


def test_uncovered_pixels_are_ignored_label():
    masks = np.zeros((1, 2, 2))
    masks[0, 0, 0] = 1
    assert query_marginal_from_instances([0.5], [0], masks, 2).tolist() == [[0, 255], [255, 255]]
    assert rasterize([0.5], [0], masks, 0.9).tolist() == [[255, 255], [255, 255]]


def test_rasterize_highest_score_wins():
    masks = np.ones((2, 2, 2))
    assert (rasterize([0.9, 0.4], [1, 0], masks, 0.3) == 1).all()


def test_miou_skips_void_and_absent_classes():
    label = np.array([[0, 0, 1, 255]])
    pred = np.array([[0, 1, 1, 0]])
    miou, iou = mean_iou(confusion_counts(pred, label, 3))
    assert iou[:2].tolist() == [50, 50] and np.isnan(iou[2]) and miou == 50


def test_detection_ece():
    g = dict(images=[dict(id=i, file_name="%d.jpg" % i, width=SIZE, height=SIZE) for i in range(1, 5)],
             categories=[dict(id=1, name="rock")],
             annotations=[annotation(i, i, 1, rect(0, 0, 10, 10)) for i in range(1, 5)])
    dt = [detection(i, 1, rect(0, 0, 10, 10) if i < 4 else rect(20, 20, 10, 10), 0.95) for i in range(1, 5)]
    r = detection_ece(match(g, dt))  # 3 of 4 correct at confidence 0.95
    assert r["ece"] == pytest.approx(20) and r["precision"] == 75 and r["n"] == 4
    assert detection_ece(match(g, dt), min_score=0.97)["n"] == 0
