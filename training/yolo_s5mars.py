# YOLO-seg baseline on S5Mars. Runs AFTER the S5Mars prep cell, which writes
# /kaggle/working/s5mars_{train,val,test,test_easy}_coco.json from the chosen lists.
# Same labels (COCO polygons -> YOLO polygons), input size from the run config, best-on-val selection,
# and test scoring with the SAME pycocotools protocol as the Mask DINO models.
import json
import os
import shutil
import subprocess
import time

import numpy as np
import torch

RUN = json.load(open("/kaggle/working/yolo_run_config.json"))
WORK = "/kaggle/working"
OUT = os.path.join(WORK, "run_output")
YDATA = "/tmp/yolo_s5mars"
CLASSES = ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"]
THINGS = [6, 7, 8, 9]  # rock, rover, trace, hole (COCO category ids)
S5ROOT = open(os.path.join(WORK, "s5mars_root_path.txt")).read().strip()
IMG_ROOT = os.path.join(S5ROOT, "images")
os.makedirs(OUT, exist_ok=True)


def flat(fn):
    return fn.replace("/", "__")


def export_split(split):
    coco = json.load(open(os.path.join(WORK, f"s5mars_{split}_coco.json")))
    idir, ldir = os.path.join(YDATA, "images", split), os.path.join(YDATA, "labels", split)
    os.makedirs(idir, exist_ok=True)
    os.makedirs(ldir, exist_ok=True)
    by_img = {}
    for a in coco["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    for im in coco["images"]:
        dst = os.path.join(idir, flat(im["file_name"]))
        if not os.path.exists(dst):
            os.symlink(os.path.join(IMG_ROOT, im["file_name"]), dst)
        w, h = im["width"], im["height"]
        lines = []
        for a in by_img.get(im["id"], []):
            for poly in a["segmentation"]:
                if len(poly) < 6:
                    continue
                xy = np.array(poly, dtype=np.float64).reshape(-1, 2)
                xy[:, 0] = np.clip(xy[:, 0] / w, 0, 1)
                xy[:, 1] = np.clip(xy[:, 1] / h, 0, 1)
                lines.append(f"{a['category_id'] - 1} " + " ".join(f"{v:.6f}" for v in xy.ravel()))
        with open(os.path.join(ldir, os.path.splitext(flat(im["file_name"]))[0] + ".txt"), "w") as f:
            f.write("\n".join(lines))
    return coco


shutil.rmtree(YDATA, ignore_errors=True)      # images of an earlier list would stay in the training folder
cocos = {s: export_split(s) for s in ("train", "val", "test")}
_train = {im["file_name"] for im in cocos["train"]["images"]}
for s in ("val", "test"):
    n_seen = sum(im["file_name"] in _train for im in cocos[s]["images"])
    if n_seen:
        print(f"WARNING: {n_seen} images of the {s} list are also training images")
yaml_path = os.path.join(YDATA, "data.yaml")
with open(yaml_path, "w") as f:
    f.write(f"path: {YDATA}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n")
    for i, c in enumerate(CLASSES):
        f.write(f"  {i}: {c}\n")

# Equal sample budget to Mask DINO: 20k iterations x batch 8 = 160k image presentations.
n_train = len(cocos["train"]["images"])
epochs = int(RUN.get("epochs") or max(10, round(160000 / n_train)))
print(f"S5Mars train {n_train} images -> {epochs} epochs (160k presentations)")

proj, name = os.path.join(OUT, "yolo"), RUN["run_id"]
DEVICES = ",".join(map(str, range(max(1, torch.cuda.device_count()))))      # two T4 GPUs in the reported runs
best = os.path.join(proj, name, "weights", "best.pt")
if not os.path.exists(best):
    cmd = ["yolo", "segment", "train", f"data={yaml_path}", f"model={RUN['model']}", f"imgsz={RUN['imgsz']}",
           f"epochs={epochs}", f"batch={RUN['batch']}", f"device={DEVICES}", f"seed={RUN['seed']}", "deterministic=False",
           f"project={proj}", f"name={name}", "exist_ok=True", "patience=0", "workers=4", "amp=True",
           "plots=False", "val=True"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

# ---------------------------------------------------------------- evaluation (same protocol)
from pycocotools import mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from ultralytics import YOLO

model = YOLO(best)


def predict_coco(split):
    coco = cocos[split] if split in cocos else json.load(open(os.path.join(WORK, f"s5mars_{split}_coco.json")))
    res = []
    for im in coco["images"]:
        r = model.predict(os.path.join(IMG_ROOT, im["file_name"]), imgsz=RUN["imgsz"], conf=0.001, iou=0.7,
                          max_det=100, retina_masks=True, verbose=False, device=0)[0]
        if r.masks is None:
            continue
        masks = r.masks.data.cpu().numpy().astype(np.uint8)
        boxes = r.boxes.xyxy.cpu().numpy()
        for m, b, c, s in zip(masks, boxes, r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            if m.shape != (im["height"], im["width"]):
                import cv2
                m = cv2.resize(m, (im["width"], im["height"]), interpolation=cv2.INTER_NEAREST)
            rle = mask_util.encode(np.asfortranarray(m))
            rle["counts"] = rle["counts"].decode("ascii")
            res.append({"image_id": im["id"], "category_id": int(c) + 1, "score": float(s), "segmentation": rle,
                        "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])]})
    return res


def ap(gt_json, preds, cat_ids=None):
    gt = COCO(gt_json)
    dt = gt.loadRes(preds)
    out = {}
    for t in ("bbox", "segm"):
        ev = COCOeval(gt, dt, t)
        if cat_ids:
            ev.params.catIds = cat_ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
        out[t] = {k: float(ev.stats[i] * 100) for i, k in enumerate(("AP", "AP50", "AP75", "APs", "APm", "APl"))}
    return out


summary = {"run_config": RUN, "epochs": epochs, "weights": best, "coco": {}, "subset_ap": {}}
for split in ("val", "test", "test_easy"):
    gt_json = os.path.join(WORK, f"s5mars_{split}_coco.json")
    if not json.load(open(gt_json))["images"]:      # the lists of the overlap experiment have no separate easy images
        continue
    preds = predict_coco(split)
    json.dump(preds, open(os.path.join(OUT, f"yolo_{split}_results.json"), "w"))
    summary["coco"][split] = ap(gt_json, preds)
    summary["subset_ap"][split] = {"things": ap(gt_json, preds, THINGS),
                                   "stuff": ap(gt_json, preds, [i for i in range(1, 10) if i not in THINGS])}

# T4 latency, batch 1, FP16, end-to-end (pre + inference + NMS/mask post), 50 warm-up + 300 timed
imgs = [os.path.join(IMG_ROOT, im["file_name"]) for im in cocos["test"]["images"][:300]]
for p in imgs[:50]:
    model.predict(p, imgsz=RUN["imgsz"], half=True, verbose=False, device=0)
torch.cuda.synchronize()
speeds = []
t0 = time.time()
for p in imgs:
    r = model.predict(p, imgsz=RUN["imgsz"], half=True, verbose=False, device=0)[0]
    speeds.append(r.speed)
torch.cuda.synchronize()
wall = (time.time() - t0) / len(imgs)
summary["latency_t4"] = {"wall_ms_per_img": wall * 1000, "fps": 1.0 / wall,
                         **{f"{k}_ms": float(np.mean([s[k] for s in speeds])) for k in speeds[0]},
                         "params_M": sum(p.numel() for p in model.model.parameters()) / 1e6}
json.dump(summary, open(os.path.join(OUT, "eval_summary.json"), "w"), indent=2)
print(json.dumps({k: summary[k] for k in ("coco", "latency_t4")}, indent=1))
for p in os.listdir(os.path.join(proj, name, "weights")):
    if p not in ("best.pt",):
        os.remove(os.path.join(proj, name, "weights", p))
