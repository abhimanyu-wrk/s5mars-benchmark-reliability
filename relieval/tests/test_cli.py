import csv
import json

import cv2
import numpy as np
import pytest

from conftest import SIZE
from relieval.cli import main


def test_ap(files, capsys, tmp_path):
    out = tmp_path / "ap.csv"
    assert main(["ap", "--gt", str(files / "gt.json"), "--dt", str(files / "dt0.json"), "--rare", "hole", "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "without hole" in text and "instance-weighted" in text
    assert [r["n_gt"] for r in csv.DictReader(open(out))] == ["24", "12", "2"]


def test_void_clip(files, tmp_path, capsys):
    out = tmp_path / "clip.json"
    assert main(["void-clip", "--gt", str(files / "gt.json"), "--dt", str(files / "dt0.json"), "--out", str(out)]) == 0
    assert json.loads(capsys.readouterr().out)["kept"] == len(json.load(open(out)))


def test_qm(files, tmp_path, capsys, gt):
    from pycocotools import mask as mu
    for im in gt["images"]:
        label = np.zeros((SIZE, SIZE), np.uint8)
        for a in gt["annotations"]:
            if a["image_id"] == im["id"]:
                label[mu.decode(a["segmentation"]) > 0] = a["category_id"]
        cv2.imwrite(str(tmp_path / (im["file_name"].split("/")[1][:-4] + ".png")), label)
    assert main(["qm", "--gt", str(files / "gt.json"), "--dt", str(files / "dt0.json"), "--labels", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("query-marginal") and float(lines[0].split()[2]) > 30


@pytest.mark.parametrize("extra", [[], ["--cluster-regex", r"^(\d{4})M[LR]"]])
def test_bootstrap(files, capsys, extra):
    dt = [str(files / ("dt%d.json" % i)) for i in range(3)]
    assert main(["bootstrap", "--gt", str(files / "gt.json"), "--a", *dt[:2], "--b", dt[2], "--n-boot", "20",
                 "--rare", "hole", *extra]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["class-mean AP"]["n_a"] == 2 and r["resampled"].startswith("clusters (4)" if extra else "images (12)")


def test_compare_and_calibration(files, capsys):
    assert main(["compare", "--a", "46.9", "47.8", "46.0", "--b", "45.7", "46.3", "45.1", "--paired", "--margin", "1"]) == 0
    r = json.loads(capsys.readouterr().out)
    assert r["paired"]["n_positive"] == 3 and "tost_p_margin_1" in r
    assert main(["calibration", "--gt", str(files / "gt.json"), "--dt", str(files / "dt0.json"), "--min-score", "0.3"]) == 0
    assert 0 <= json.loads(capsys.readouterr().out)["ece"] <= 100


def test_overlap(tmp_path, capsys):
    (tmp_path / "train.txt").write_text("a.jpg\nb.jpg\nb.jpg\n")
    (tmp_path / "test.json").write_text('["easy/a.png", "c.png"]')
    args = ["overlap", "train=%s" % (tmp_path / "train.txt"), "test=%s" % (tmp_path / "test.json")]
    assert main(args) == 0
    assert main(args + ["--strict"]) == 1
    assert "1 shared images" in capsys.readouterr().out
