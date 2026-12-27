"""S5Mars checkpoints on the AI4MARS gold test set without AI4MARS training (cross-sensor transfer)."""
import argparse
import glob
import json
import os
import sys
import cv2
import numpy as np
import torch

sys.path.insert(0, "/kaggle/working/MaskDINO")
from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog, MetadataCatalog
from detectron2.engine import DefaultPredictor
from detectron2.projects.deeplab import add_deeplab_config
from maskdino.config import add_maskdino_config

S5MARS_CLASSES = ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"]
AI4_NAMES = ["Soil", "Bedrock", "Sand", "Big Rock"]
S5_TO_AI4 = {2: 0, 4: 1, 3: 2, 5: 3}


def find_ai4mars_msl_root():
    for cand in (
        "/kaggle/input/ai4mars-terrainaware-autonomous-driving-on-mars/ai4mars-dataset-merged-0.1/msl",
    ):
        if os.path.isdir(cand):
            return cand
    matches = sorted(glob.glob("/kaggle/input/**/msl", recursive=True))
    for m in matches:
        if os.path.isdir(os.path.join(m, "labels", "test", "masked-gold-min1-100agree")):
            return m
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--ptpe", action="store_true")
    ap.add_argument("--pgcp", action="store_true")
    ap.add_argument("--ggce", action="store_true")
    ap.add_argument("--amws", action="store_true")
    args = ap.parse_args()

    msl_root = find_ai4mars_msl_root()
    if msl_root is None:
        print("AI4MARS dataset not attached; skipping zero-shot transfer eval.")
        return

    lbl_dir = os.path.join(msl_root, "labels", "test", "masked-gold-min1-100agree")
    img_dir = os.path.join(msl_root, "images", "edr")
    lbl_files = sorted(glob.glob(os.path.join(lbl_dir, "*.png")))
    print(f"Found {len(lbl_files)} AI4MARS gold test masks at {lbl_dir}")

    if "zs_s5mars_meta" not in DatasetCatalog:
        DatasetCatalog.register("zs_s5mars_meta", lambda: [])
        MetadataCatalog.get("zs_s5mars_meta").set(thing_classes=S5MARS_CLASSES)

    cfg = get_cfg()
    add_deeplab_config(cfg)
    add_maskdino_config(cfg)
    cfg.merge_from_file("/kaggle/working/MaskDINO/configs/coco/instance-segmentation/maskdino_R50_bs16_50ep_3s.yaml")
    cfg.DATASETS.TRAIN = ("zs_s5mars_meta",)
    cfg.MODEL.WEIGHTS = args.ckpt
    cfg.MODEL.SEM_SEG_HEAD.NUM_CLASSES = 9
    cfg.MODEL.MaskDINO.NUM_CLASSES = 9
    cfg.MODEL.MaskDINO.NUM_OBJECT_QUERIES = 100
    cfg.TEST.DETECTIONS_PER_IMAGE = 100
    cfg.MODEL.MaskDINO.USE_PTPE = args.ptpe
    cfg.MODEL.MaskDINO.USE_PGCP = args.pgcp
    cfg.MODEL.MaskDINO.USE_GGCE = args.ggce
    cfg.MODEL.MaskDINO.USE_AMWS = args.amws
    cfg.MODEL.MaskDINO.TEST.INSTANCE_ON = True
    cfg.MODEL.MaskDINO.TEST.SEMANTIC_ON = True
    cfg.INPUT.MASK_FORMAT = "bitmask"
    cfg.INPUT.IMAGE_SIZE = 512
    cfg.INPUT.MIN_SIZE_TEST = 512
    cfg.INPUT.MAX_SIZE_TEST = 640
    cfg.MODEL.DEVICE = "cuda"
    cfg.freeze()

    device = torch.device("cuda")
    predictor = DefaultPredictor(cfg)
    s5_idx_for_ai4 = torch.tensor([2, 4, 3, 5], dtype=torch.long, device=device)

    inter_zs = torch.zeros((3, 4), dtype=torch.int64, device=device)
    union_zs = torch.zeros((3, 4), dtype=torch.int64, device=device)
    corr_pix = torch.zeros(3, dtype=torch.int64, device=device)
    tot_pix = torch.zeros(3, dtype=torch.int64, device=device)

    for lbl_p in lbl_files:
        base = os.path.basename(lbl_p)
        stem = base.replace("_merged.png", "").replace(".png", "")
        img_p = None
        for ext in (".JPG", ".jpg", ".PNG", ".png"):
            cand = os.path.join(img_dir, stem + ext)
            if os.path.exists(cand):
                img_p = cand
                break
        if img_p is None:
            continue

        img = cv2.imread(img_p)
        gt_raw = cv2.imread(lbl_p, cv2.IMREAD_GRAYSCALE)
        if img is None or gt_raw is None:
            continue

        gt_t = torch.as_tensor(gt_raw, dtype=torch.long, device=device)
        valid = (gt_t >= 0) & (gt_t <= 3)
        n_val = valid.sum()
        if int(n_val.item()) == 0:
            continue

        with torch.no_grad():
            out = predictor(img)
            inst = out["instances"]
            scores = inst.scores
            classes = inst.pred_classes.long()
            masks = inst.pred_masks.bool()
            order_all = torch.argsort(scores, descending=False)

            for m_i, tau in enumerate((0.30, 0.10)):
                pred_map = torch.full_like(gt_t, 255)
                sel = order_all[scores[order_all] >= tau]
                for q_i in sel:
                    c_s5 = int(classes[q_i].item())
                    if c_s5 in S5_TO_AI4:
                        pred_map[masks[q_i]] = S5_TO_AI4[c_s5]
                corr_pix[m_i] += ((pred_map == gt_t) & valid).sum()
                tot_pix[m_i] += n_val
                for c in range(4):
                    b_gt = (gt_t == c) & valid
                    b_pr = (pred_map == c) & valid
                    inter_zs[m_i, c] += torch.logical_and(b_gt, b_pr).sum()
                    union_zs[m_i, c] += torch.logical_or(b_gt, b_pr).sum()

            if "sem_seg" in out:
                sem_4 = out["sem_seg"].index_select(0, s5_idx_for_ai4).argmax(dim=0)
                corr_pix[2] += ((sem_4 == gt_t) & valid).sum()
                tot_pix[2] += n_val
                for c in range(4):
                    b_gt = (gt_t == c) & valid
                    b_pr = (sem_4 == c) & valid
                    inter_zs[2, c] += torch.logical_and(b_gt, b_pr).sum()
                    union_zs[2, c] += torch.logical_or(b_gt, b_pr).sum()

    res = {}
    for m_i, m_name in enumerate(("instance_tau_0.30", "instance_tau_0.10", "query_marginal_4cls")):
        ious = {}
        for c in range(4):
            u = int(union_zs[m_i, c].item())
            ii = int(inter_zs[m_i, c].item())
            ious[AI4_NAMES[c]] = round((ii / u * 100.0) if u > 0 else 0.0, 2)
        res[m_name] = {
            "per_class_iou": ious,
            "mIoU": round(float(np.mean(list(ious.values()))), 2),
            "pixel_acc": round(float(corr_pix[m_i].item() / max(int(tot_pix[m_i].item()), 1) * 100.0), 2),
        }

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print("Zero-Shot S5Mars -> AI4MARS:", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
