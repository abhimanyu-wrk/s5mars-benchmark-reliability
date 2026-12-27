import contextlib
import copy
import io

import numpy as np
import pytest
from pycocotools.cocoeval import COCOeval

from conftest import annotation, detection, make_dt, rect
from relieval import class_ap, instance_weighted_ap, load_coco, load_results, match, per_class_ap, summarize_ap


def coco_ap(gt, dt, iou_type="segm"):
    g = load_coco(copy.deepcopy(gt))
    d = load_results(g, dt)
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(g, d, iou_type)
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    p = ev.eval["precision"][:, :, :, 0, 2]
    return 100 * ev.stats[0], np.array([100 * p[:, :, k][p[:, :, k] > -1].mean() for k in range(p.shape[2])])


@pytest.mark.parametrize("iou_type", ["segm", "bbox"])
def test_equals_cocoeval(gt, dts, iou_type):
    for dt in dts:
        ap, per_class = coco_ap(gt, dt, iou_type)
        m = match(gt, dt, iou_type)
        assert np.allclose(class_ap(m), per_class, atol=1e-9)
        assert abs(summarize_ap(m)["class_mean"] - ap) < 1e-9


def test_crowd_is_ignored(gt, dts):
    g = copy.deepcopy(gt)
    g["annotations"][0]["iscrowd"] = 1
    m = match(g, dts[0])
    assert np.allclose(class_ap(m), coco_ap(g, dts[0])[1], atol=1e-9)
    assert m.gt_counts[0] == match(gt, dts[0]).gt_counts[0] - 1


def test_weights_equal_duplicated_images(gt, dts):
    """Weighting an image by k gives the COCO AP of a test set that contains the image k times."""
    mult = np.random.default_rng(5).integers(0, 4, len(gt["images"]))
    big, dt_big = dict(gt, images=[], annotations=[]), []
    for im, k in zip(gt["images"], mult):
        for _ in range(k):
            new = len(big["images"]) + 1
            big["images"].append(dict(im, id=new))
            big["annotations"] += [dict(a, id=len(big["annotations"]) + 1 + n, image_id=new) for n, a in enumerate(
                [a for a in gt["annotations"] if a["image_id"] == im["id"]])]
            dt_big += [dict(d, image_id=new) for d in dts[0] if d["image_id"] == im["id"]]
    weighted = class_ap(match(gt, dts[0]), mult)
    assert np.allclose(weighted, coco_ap(big, dt_big)[1], atol=1e-9)


def test_counts_rare_and_instance_weighting(gt, dts):
    m = match(gt, dts[0])
    rows = per_class_ap(m)
    assert [r["n_gt"] for r in rows] == [24, 12, 2] and rows[2]["n_images"] == 2
    ap = np.array([r["ap"] for r in rows])
    s = summarize_ap(m, rare=["hole"])
    assert s["class_mean_without_rare"] == pytest.approx(ap[:2].mean())
    assert s["instance_weighted"] == pytest.approx((24 * ap[0] + 12 * ap[1] + 2 * ap[2]) / 38)
    assert summarize_ap(m, rare_below=5) == s
    with pytest.raises(ValueError):
        summarize_ap(m, rare=["holes"])


def test_rare_class_moves_class_mean_only(gt):
    """Losing 2 of 38 instances costs a third of class-mean AP but about 5% of instance-weighted AP."""
    perfect = [detection(a["image_id"], a["category_id"], rect(*(int(v) for v in a["bbox"])), 0.9)
               for a in gt["annotations"]]
    full = summarize_ap(match(gt, perfect))
    lost = summarize_ap(match(gt, [d for d in perfect if d["category_id"] != 3]))
    assert full["class_mean"] == pytest.approx(100) and lost["class_mean"] == pytest.approx(200 / 3)
    assert lost["instance_weighted"] == pytest.approx(100 * 36 / 38)


def test_empty_results_and_absent_class(gt):
    assert np.all(class_ap(match(gt, [])) == 0)
    g = dict(gt, categories=gt["categories"] + [dict(id=4, name="rover")])
    m = match(g, make_dt(gt, np.random.default_rng(1)))
    ap = class_ap(m)
    assert np.isnan(ap[3]) and np.isfinite(summarize_ap(m)["class_mean"])
    assert np.isfinite(instance_weighted_ap(ap, m.gt_counts))


def test_iou_threshold(gt, dts):
    m = match(gt, dts[0])
    assert np.all(class_ap(m, iou=0.5) >= class_ap(m, iou=0.95))
    with pytest.raises(ValueError):
        class_ap(m, iou=0.33)
    with pytest.raises(ValueError):
        class_ap(m, weights=[1.0])


def test_match_is_order_independent(gt, dts):
    a = annotation(1, 1, 1, rect(0, 0, 5, 5))  # helper sanity check: RLE area equals the mask area
    assert a["area"] == 25
    assert np.allclose(class_ap(match(gt, dts[0])), class_ap(match(gt, dts[0][::-1])))
