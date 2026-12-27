# AI4MARS MSL data preparation with a HELD-OUT VALIDATION SPLIT.
# - 1,000 crowd-labelled training images (seed 42, image-level) are held out as validation
#   for checkpoint selection and tau selection; the 322-image expert gold test split is
#   never used for selection.
# - Contour-to-COCO conversion is identical to the original notebook (RETR_EXTERNAL,
#   CHAIN_APPROX_SIMPLE, >= 10 px), and each image record also stores `label_path`.
import concurrent.futures
import glob
import json
import os
import random

import cv2
import numpy as np

WORK = "/kaggle/working"
N_VAL = 1000
CATS = [{"id": 1, "name": "Soil"}, {"id": 2, "name": "Bedrock"}, {"id": 3, "name": "Sand"}, {"id": 4, "name": "Big Rock"}]


def find_msl_root():
    for cand in (
        "/kaggle/input/ai4mars-terrainaware-autonomous-driving-on-mars/ai4mars-dataset-merged-0.1/msl",
    ):
        if os.path.isdir(cand):
            return cand
    for m in sorted(glob.glob("/kaggle/input/**/msl", recursive=True)):
        if os.path.isdir(os.path.join(m, "labels", "test", "masked-gold-min1-100agree")):
            return m
    raise FileNotFoundError("AI4MARS msl root not found")


MSL = find_msl_root()
IMG_DIR = os.path.join(MSL, "images", "edr")
TRAIN_LBL = os.path.join(MSL, "labels", "train")
TEST_LBL = os.path.join(MSL, "labels", "test", "masked-gold-min1-100agree")
open(os.path.join(WORK, "ai4mars_msl_root.txt"), "w").write(MSL)


def pair_list(label_dir):
    pairs = []
    for name in sorted(f for f in os.listdir(label_dir) if f.endswith(".png")):
        stem = name.replace("_merged.png", "").replace(".png", "")
        for ext in (".JPG", ".jpg", ".PNG", ".png"):
            if os.path.exists(os.path.join(IMG_DIR, stem + ext)):
                pairs.append((stem + ext, os.path.join(label_dir, name)))
                break
    return pairs


def _convert(task):
    img_id, img_file, lbl_path = task
    mask = cv2.imread(lbl_path, cv2.IMREAD_GRAYSCALE)
    if mask is None:
        return None
    h, w = mask.shape[:2]
    rec = {"id": img_id, "file_name": img_file, "height": int(h), "width": int(w), "label_path": lbl_path}
    anns = []
    for val in range(4):
        binary = (mask == val).astype(np.uint8)
        if binary.sum() < 10:
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 10.0 or len(cnt) < 3:
                continue
            poly = cnt.flatten().astype(float).tolist()
            if len(poly) < 6:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            anns.append({"image_id": img_id, "category_id": val + 1, "segmentation": [poly], "area": area,
                         "bbox": [float(x), float(y), float(bw), float(bh)], "iscrowd": 0})
    return rec, anns


def build(pairs, out_path, label):
    if os.path.exists(out_path):
        print(f"cached: {out_path}")
        return
    tasks = [(i, f, l) for i, (f, l) in enumerate(pairs, start=1)]
    images, annotations, aid = [], [], 1
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 2)) as ex:
        for res in ex.map(_convert, tasks, chunksize=64):
            if res is None:
                continue
            rec, anns = res
            images.append(rec)
            for a in anns:
                a["id"] = aid
                aid += 1
                annotations.append(a)
    json.dump({"info": {"description": f"AI4MARS MSL ({label})", "version": "1.0"}, "licenses": [],
               "images": images, "annotations": annotations, "categories": CATS}, open(out_path, "w"))
    print(f"wrote {out_path}: {len(images)} images, {len(annotations)} instances")


train_pairs = pair_list(TRAIN_LBL)
test_pairs = pair_list(TEST_LBL)
split_file = os.path.join(WORK, "ai4mars_split_ids.json")
if os.path.exists(split_file):
    split = json.load(open(split_file))
else:
    files = sorted(f for f, _ in train_pairs)
    rng = random.Random(42)
    rng.shuffle(files)
    split = {"seed": 42, "val": sorted(files[:N_VAL]), "train": sorted(files[N_VAL:]),
             "test": sorted(f for f, _ in test_pairs)}
    json.dump(split, open(split_file, "w"), indent=1)
val_set = set(split["val"])
print(f"AI4MARS MSL: {len(train_pairs)} crowd-labelled pairs -> train {len(train_pairs) - len(val_set)}, "
      f"val {len(val_set)}; gold test {len(test_pairs)}")

build([p for p in train_pairs if p[0] not in val_set], os.path.join(WORK, "ai4mars_train_split_coco.json"), "train")
build([p for p in train_pairs if p[0] in val_set], os.path.join(WORK, "ai4mars_val_split_coco.json"), "val")
build(test_pairs, os.path.join(WORK, "ai4mars_test_coco.json"), "gold test")
