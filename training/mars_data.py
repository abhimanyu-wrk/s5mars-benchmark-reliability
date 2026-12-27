"""Shared dataset presets, registration and raw-label loading for all runs.

Written to /kaggle/working/MaskDINO/mars_data.py by the notebook. Imported by
train_mars.py, eval_mars.py and the evaluation-only notebooks.
"""
import glob
import json
import os

import cv2
import numpy as np

RUN_CFG_PATH = "/kaggle/working/mars_run_config.json"
WORK = "/kaggle/working"


def load_run_cfg(path=RUN_CFG_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# ---------------------------------------------------------------------------
# Presets: identical to the original per-dataset notebooks.
# ---------------------------------------------------------------------------
PRESETS = {
    "s5mars": {
        "classes": ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"],
        "thing_classes": ["rock", "rover", "trace", "hole"],
        "min_area": 9,
        "image_size": 512, "min_size_train": (448, 480, 512, 576), "max_size_train": 640,
        "min_size_test": 512, "max_size_test": 640,
        "num_queries": 100, "ims_per_batch": 8, "warmup": 1000,
        "max_iter": 20000, "steps": (14000, 18000), "eval_period": 2000,
        "train": "s5mars_train", "val": "s5mars_val",
        "eval_splits": ["s5mars_val", "s5mars_test", "s5mars_test_easy"],
        "void_aware_splits": ["s5mars_test"],
    },
    "synmars": {
        "classes": ["big rock", "small rock", "gravel", "bedrock", "ridge", "sand", "soil", "sky"],
        "thing_classes": ["big rock", "small rock", "gravel"],
        "min_area": 4,
        "image_size": 512, "min_size_train": (448, 480, 512), "max_size_train": 512,
        "min_size_test": 512, "max_size_test": 512,
        "num_queries": 100, "ims_per_batch": 8, "warmup": 1500,
        "max_iter": 60000, "steps": (42000, 54000), "eval_period": 4000,
        "train": "synmars_train", "val": "synmars_val",
        "eval_splits": ["synmars_val", "synmars_test"],
        "void_aware_splits": [],
    },
    "ai4mars": {
        "classes": ["Soil", "Bedrock", "Sand", "Big Rock"],
        "thing_classes": ["Big Rock"],
        "min_area": 10,
        "image_size": 800, "min_size_train": (640, 704, 768, 800), "max_size_train": 800,
        "min_size_test": 800, "max_size_test": 800,
        "num_queries": 300, "ims_per_batch": 4, "warmup": 1500,
        "max_iter": 44000, "steps": (31000, 39000), "eval_period": 4000,
        "train": "ai4mars_train", "val": "ai4mars_val",
        "eval_splits": ["ai4mars_val", "ai4mars_test"],
        "void_aware_splits": ["ai4mars_test"],
    },
}


def preset(dataset):
    return PRESETS[dataset]


# ---------------------------------------------------------------------------
# Roots
# ---------------------------------------------------------------------------
def _read_stamp(name):
    p = os.path.join(WORK, name)
    if os.path.exists(p):
        with open(p, "r", encoding="utf-8") as f:
            v = f.read().strip()
        if os.path.exists(v):
            return v
    return None


def s5mars_root():
    v = _read_stamp("s5mars_root_path.txt")
    if v:
        return v
    for cand in ("/kaggle/input/s5marsdataset/S5Mars_data",):
        if os.path.isdir(cand):
            return cand
    m = sorted(glob.glob("/kaggle/input/**/S5Mars_data", recursive=True))
    if m:
        return m[0]
    raise FileNotFoundError("S5Mars_data not found")


def synmars_root():
    v = _read_stamp("synmars_root_path.txt")
    if v:
        return v
    for cand in ("/kaggle/input/synmars-tw/SynMars-TW",):
        if os.path.isdir(cand):
            return cand
    m = sorted(glob.glob("/kaggle/input/**/SynMars-TW", recursive=True))
    if m:
        return m[0]
    raise FileNotFoundError("SynMars-TW not found")


def ai4mars_msl_root():
    v = _read_stamp("ai4mars_msl_root.txt")
    if v:
        return v
    for cand in (
        "/kaggle/input/ai4mars-terrainaware-autonomous-driving-on-mars/ai4mars-dataset-merged-0.1/msl",
    ):
        if os.path.isdir(cand):
            return cand
    for m in sorted(glob.glob("/kaggle/input/**/msl", recursive=True)):
        if os.path.isdir(os.path.join(m, "labels", "test", "masked-gold-min1-100agree")):
            return m
    raise FileNotFoundError("AI4MARS msl root not found")


# ---------------------------------------------------------------------------
# Split registry: name -> (coco_json, image_root)
# ---------------------------------------------------------------------------
def split_table(dataset):
    if dataset == "s5mars":
        img_root = os.path.join(s5mars_root(), "images")
        return {
            "s5mars_train": (f"{WORK}/s5mars_train_coco.json", img_root),
            "s5mars_val": (f"{WORK}/s5mars_val_coco.json", img_root),
            "s5mars_test": (f"{WORK}/s5mars_test_coco.json", img_root),
            "s5mars_test_easy": (f"{WORK}/s5mars_test_easy_coco.json", img_root),
        }
    if dataset == "synmars":
        r = synmars_root()
        return {
            "synmars_train": (f"{WORK}/synmars_train_coco.json", os.path.join(r, "images", "training")),
            "synmars_val": (f"{WORK}/synmars_val_coco.json", os.path.join(r, "images", "validation")),
            "synmars_test": (f"{WORK}/synmars_test_coco.json", os.path.join(r, "images", "testing")),
        }
    if dataset == "ai4mars":
        img_root = os.path.join(ai4mars_msl_root(), "images", "edr")
        return {
            "ai4mars_train": (f"{WORK}/ai4mars_train_split_coco.json", img_root),
            "ai4mars_val": (f"{WORK}/ai4mars_val_split_coco.json", img_root),
            "ai4mars_test": (f"{WORK}/ai4mars_test_coco.json", img_root),
        }
    raise ValueError(dataset)


def register_all(dataset):
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances

    classes = PRESETS[dataset]["classes"]
    for name, (json_path, img_root) in split_table(dataset).items():
        if os.path.exists(json_path) and name not in DatasetCatalog:
            register_coco_instances(name, {}, json_path, img_root)
            MetadataCatalog.get(name).set(thing_classes=classes)


# ---------------------------------------------------------------------------
# Raw ground-truth class maps (0..C-1, 255 = void/unlabeled)
# ---------------------------------------------------------------------------
def _decode_s5mars(m):
    if m.ndim == 3:
        m = m[:, :, 0]
    out = np.full(m.shape, 255, dtype=np.uint8)
    valid = (m >= 1) & (m <= 9)
    out[valid] = m[valid] - 1
    return out


_SYN_RGB = [(255, 255, 0), (255, 150, 0), (255, 0, 0), (0, 255, 0),
            (255, 190, 255), (0, 255, 255), (0, 0, 255), (102, 102, 102)]
_SYN_LUT = None
_SYN_GRAY = None


def _decode_synmars(m):
    global _SYN_LUT, _SYN_GRAY
    if _SYN_LUT is None:
        _SYN_LUT = np.full(1 << 24, 255, dtype=np.uint8)
        _SYN_GRAY = np.full(256, 255, dtype=np.uint8)
        for idx, (r, g, b) in enumerate(_SYN_RGB):
            _SYN_LUT[(b << 16) | (g << 8) | r] = idx
            gv = int(cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2GRAY)[0, 0])
            _SYN_GRAY[gv] = idx
    if m.ndim == 3:
        bgr = m[:, :, :3].astype(np.int32)
        return _SYN_LUT[(bgr[:, :, 0] << 16) | (bgr[:, :, 1] << 8) | bgr[:, :, 2]]
    uniq = np.unique(m)
    if np.all((uniq <= 7) | (uniq == 255)):
        return m.astype(np.uint8)
    if np.all(((uniq >= 1) & (uniq <= 8)) | (uniq == 255)):
        out = np.full_like(m, 255, dtype=np.uint8)
        v = (m >= 1) & (m <= 8)
        out[v] = m[v] - 1
        return out
    return _SYN_GRAY[m]


def _synmars_ann_dir(split_dir_name):
    r = synmars_root()
    for sub in (f"{split_dir_name}_24", split_dir_name):
        d = os.path.join(r, "annotations", sub)
        if os.path.isdir(d):
            return d
    raise FileNotFoundError(split_dir_name)


def load_gt_map(dataset, split_name, img_rec):
    """Returns (H, W) uint8 class map with 255 = void, or None if missing."""
    if dataset == "s5mars":
        diff, fname = img_rec["file_name"].split("/", 1)
        stem = os.path.splitext(fname)[0]
        m = cv2.imread(os.path.join(s5mars_root(), "labels", diff, f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        return None if m is None else _decode_s5mars(m)
    if dataset == "synmars":
        sub = {"synmars_train": "training", "synmars_val": "validation", "synmars_test": "testing"}[split_name]
        stem = os.path.splitext(os.path.basename(img_rec["file_name"]))[0]
        m = cv2.imread(os.path.join(_synmars_ann_dir(sub), f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        return None if m is None else _decode_synmars(m)
    if dataset == "ai4mars":
        p = img_rec.get("label_path")
        m = cv2.imread(p, cv2.IMREAD_GRAYSCALE) if p else None
        if m is None:
            return None
        out = np.full(m.shape, 255, dtype=np.uint8)
        v = m <= 3
        out[v] = m[v]
        return out
    raise ValueError(dataset)


def image_path(dataset, split_name, img_rec):
    _, img_root = split_table(dataset)[split_name]
    return os.path.join(img_root, img_rec["file_name"])
