"""Evaluation of one checkpoint: COCO AP, void-aware AP, semantic maps (mIoU) and PQ.

For one checkpoint (model config from /kaggle/working/mars_run_config.json):
  1. Standard COCO box/mask AP on every eval split (Detectron2 COCOEvaluator, as before).
  2. Void-aware COCO AP (predictions clipped to annotated pixels) on sparse splits.
  3. Thing-only and stuff-only COCO AP.
  4. One predictor pass per split computing, per image:
       - training-free semantic rasterization at tau in TAUS + query-marginal (QM) map;
       - panoptic quality (PQ / SQ / RQ, things vs stuff) at score thresholds PQ_THRS.
     Per-image counts are saved (perimage_<split>.npz) for paired bootstrap / t-tests.
Outputs: <out_dir>/eval_summary.json and <out_dir>/perimage_<split>.npz
"""
import argparse
import copy
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pycocotools.mask as mask_util
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.data import build_detection_test_loader
from detectron2.engine import DefaultPredictor
from detectron2.evaluation import COCOEvaluator, inference_on_dataset

import mars_data
from train_mars import build_cfg, RUN, P, ARCH, Trainer  # identical model/input config to training

TAUS = (0.05, 0.10, 0.20, 0.30, 0.40, 0.50)
PQ_THRS = (0.30, 0.50)
PQ_OVERLAP = 0.8


def coco_stats(ev):
    s = ev.stats
    keys = ("AP", "AP50", "AP75", "APs", "APm", "APl")
    return {k: float(s[i] * 100.0) for i, k in enumerate(keys)}


def coco_eval_file(gt_json, preds, cat_ids=None):
    if not preds:
        return {}
    gt = COCO(gt_json)
    dt = gt.loadRes(preds)
    out = {}
    for t in ("bbox", "segm"):
        ev = COCOeval(gt, dt, t)
        if cat_ids is not None:
            ev.params.catIds = list(cat_ids)
        ev.evaluate(); ev.accumulate(); ev.summarize()
        out[t] = coco_stats(ev)
    return out


def void_aware_preds(dataset, split, gt_json, preds):
    gt = COCO(gt_json)
    cache, out = {}, []
    for p in preds:
        iid = p["image_id"]
        if iid not in cache:
            g = mars_data.load_gt_map(dataset, split, gt.imgs[iid])
            cache[iid] = None if g is None else np.asfortranarray((g != 255).astype(np.uint8))
        valid = cache[iid]
        if valid is None:
            continue
        m = mask_util.decode(p["segmentation"])
        clipped = np.asfortranarray((m & valid).astype(np.uint8))
        if int(clipped.sum()) < P["min_area"]:
            continue
        rle = mask_util.encode(clipped)
        rle["counts"] = rle["counts"].decode("utf-8")
        bb = mask_util.toBbox(rle).tolist()
        if bb[2] <= 0 or bb[3] <= 0:
            continue
        q = copy.copy(p)
        q["segmentation"], q["bbox"] = rle, [float(v) for v in bb]
        out.append(q)
    return out


def gt_segments(gt_np, thing_ids, n_cls, min_area, device):
    """GT panoptic segments: one segment per stuff class, connected components per thing class.
    Thing components smaller than min_area become void (matching the COCO conversion filter)."""
    seg = np.zeros(gt_np.shape, dtype=np.int32)
    seg_cls = [-1]
    for c in range(n_cls):
        binary = (gt_np == c)
        if not binary.any():
            continue
        if c in thing_ids:
            n, lab, stats, _ = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
            for k in range(1, n):
                if stats[k, cv2.CC_STAT_AREA] < min_area:
                    continue
                seg_cls.append(c)
                seg[lab == k] = len(seg_cls) - 1
        else:
            seg_cls.append(c)
            seg[binary] = len(seg_cls) - 1
    return torch.as_tensor(seg, dtype=torch.long, device=device), seg_cls


def pred_segments(scores, classes, masks, thr, thing_ids, shape, device):
    seg = torch.zeros(shape, dtype=torch.long, device=device)
    occupied = torch.zeros(shape, dtype=torch.bool, device=device)
    seg_cls = [-1]
    stuff_id = {}
    for i in torch.argsort(scores, descending=True).tolist():
        if float(scores[i]) < thr:
            break
        m = masks[i]
        full = int(m.sum())
        if full == 0:
            continue
        keep = m & ~occupied
        kept = int(keep.sum())
        if kept == 0 or kept / full < PQ_OVERLAP:
            continue
        c = int(classes[i])
        if c not in thing_ids and c in stuff_id:
            sid = stuff_id[c]
        else:
            seg_cls.append(c)
            sid = len(seg_cls) - 1
            if c not in thing_ids:
                stuff_id[c] = sid
        seg[keep] = sid
        occupied |= keep
    return seg, seg_cls


def pq_image(gt_seg, gt_cls, pr_seg, pr_cls, n_cls):
    """Per-class [tp, fp, fn, iou_sum] for one image (panopticapi matching rules)."""
    out = np.zeros((n_cls, 4), dtype=np.float64)
    ng, npr = len(gt_cls), len(pr_cls)
    joint = torch.bincount((gt_seg * npr + pr_seg).flatten(), minlength=ng * npr).reshape(ng, npr).cpu().numpy()
    gt_area = joint.sum(1)
    pr_area = joint.sum(0)
    void_in_pr = joint[0]
    g_matched, p_matched = set(), set()
    gi, pi = np.nonzero(joint[1:, 1:])
    for g, p in zip(gi + 1, pi + 1):
        if gt_cls[g] != pr_cls[p]:
            continue
        inter = joint[g, p]
        union = pr_area[p] + gt_area[g] - inter - void_in_pr[p]
        iou = inter / union if union > 0 else 0.0
        if iou > 0.5:
            g_matched.add(g); p_matched.add(p)
            out[gt_cls[g], 0] += 1
            out[gt_cls[g], 3] += iou
    for g in range(1, ng):
        if g not in g_matched:
            out[gt_cls[g], 2] += 1
    for p in range(1, npr):
        if p in p_matched or pr_area[p] == 0:
            continue
        if void_in_pr[p] / pr_area[p] > 0.5:
            continue
        out[pr_cls[p], 1] += 1
    return out


def summarize_pq(stats, thing_ids, classes):
    tp, fp, fn, iou = stats[..., 0], stats[..., 1], stats[..., 2], stats[..., 3]
    per = {}
    pq_c, th, st = [], [], []
    for c, name in enumerate(classes):
        denom = tp[c] + 0.5 * fp[c] + 0.5 * fn[c]
        if denom <= 0:
            continue
        pq = iou[c] / denom * 100.0
        sq = (iou[c] / tp[c] * 100.0) if tp[c] > 0 else 0.0
        rq = tp[c] / denom * 100.0
        per[name] = {"PQ": pq, "SQ": sq, "RQ": rq, "tp": int(tp[c]), "fp": int(fp[c]), "fn": int(fn[c])}
        pq_c.append(pq)
        (th if c in thing_ids else st).append(pq)
    return {"PQ": float(np.mean(pq_c)) if pq_c else float("nan"),
            "PQ_th": float(np.mean(th)) if th else float("nan"),
            "PQ_st": float(np.mean(st)) if st else float("nan"),
            "per_class": per}


def miou_from(inter, union, classes):
    ious = [(inter[c] / union[c] * 100.0) if union[c] > 0 else float("nan") for c in range(len(classes))]
    return {"per_class": {classes[c]: ious[c] for c in range(len(classes))}, "miou": float(np.nanmean(ious))}


def extended_pass(predictor, dataset, split, gt_json, device):
    classes = P["classes"]
    n_cls = len(classes)
    thing_ids = {classes.index(t) for t in P["thing_classes"]}
    images = json.load(open(gt_json, encoding="utf-8"))["images"]
    R = len(TAUS) + 1
    sem = np.zeros((len(images), R, n_cls, 2), dtype=np.int64)
    pq = np.zeros((len(images), len(PQ_THRS), n_cls, 4), dtype=np.float64)
    ids, diffs, ok = [], [], np.zeros(len(images), dtype=bool)
    for n, rec in enumerate(images):
        ids.append(rec["id"]); diffs.append(rec.get("difficulty", ""))
        img = cv2.imread(mars_data.image_path(dataset, split, rec))
        gt_np = mars_data.load_gt_map(dataset, split, rec)
        if img is None or gt_np is None:
            continue
        ok[n] = True
        gt = torch.as_tensor(gt_np, dtype=torch.long, device=device)
        valid = gt != 255
        with torch.no_grad():
            out = predictor(img)
        inst = out["instances"]
        scores, cls_, masks = inst.scores, inst.pred_classes.long(), inst.pred_masks.bool()
        asc = torch.argsort(scores)
        maps = []
        for tau in TAUS:
            pm = torch.full_like(gt, 255)
            for i in asc[scores[asc] >= tau]:
                pm[masks[i]] = cls_[i]
            maps.append(pm)
        maps.append(out["sem_seg"].argmax(dim=0) if "sem_seg" in out else torch.full_like(gt, 255))
        for r, pm in enumerate(maps):
            for c in range(n_cls):
                g = (gt == c) & valid
                p = (pm == c) & valid
                sem[n, r, c, 0] = int((g & p).sum())
                sem[n, r, c, 1] = int((g | p).sum())
        gseg, gcls = gt_segments(gt_np, thing_ids, n_cls, P["min_area"], device)
        for t, thr in enumerate(PQ_THRS):
            pseg, pcls = pred_segments(scores, cls_, masks, thr, thing_ids, gt.shape, device)
            pq[n, t] = pq_image(gseg, gcls, pseg, pcls, n_cls)
        if (n + 1) % 200 == 0:
            print(f"  [{split}] {n + 1}/{len(images)} images")
    return {"image_ids": np.array(ids), "difficulty": np.array(diffs), "ok": ok, "sem": sem, "pq": pq}


def summarize_extended(arr, mask=None):
    classes = P["classes"]
    thing_ids = {classes.index(t) for t in P["thing_classes"]}
    sel = arr["ok"] if mask is None else (arr["ok"] & mask)
    sem = arr["sem"][sel].sum(0)
    pq = arr["pq"][sel].sum(0)
    names = [f"tau_{t:.2f}" for t in TAUS] + ["query_marginal"]
    return {
        "n_images": int(sel.sum()),
        "semantic": {names[r]: miou_from(sem[r, :, 0], sem[r, :, 1], classes) for r in range(len(names))},
        "panoptic": {f"thr_{thr:.2f}": summarize_pq(pq[t], thing_ids, classes) for t, thr in enumerate(PQ_THRS)},
    }


def subset_split(split, entry, n, out_dir):
    """First n images of a split as a new COCO json, registered as <split>_first<n>
    (smoke tests only: RUN key eval_max_images)."""
    from detectron2.data import DatasetCatalog, MetadataCatalog
    from detectron2.data.datasets import register_coco_instances
    gt_json, img_root = entry
    d = json.load(open(gt_json, encoding="utf-8"))
    d["images"] = d["images"][:n]
    keep = {im["id"] for im in d["images"]}
    d["annotations"] = [a for a in d["annotations"] if a["image_id"] in keep]
    name = f"{split}_first{n}"
    path = os.path.join(out_dir, f"{name}.json")
    json.dump(d, open(path, "w", encoding="utf-8"))
    if name not in DatasetCatalog:
        register_coco_instances(name, {}, path, img_root)
        MetadataCatalog.get(name).set(thing_classes=P["classes"])
    return name, path


def warn_training_images(table, splits):
    """Prints how many images of each evaluated list are also in the training list."""
    names = lambda p: {im["file_name"] for im in json.load(open(p, encoding="utf-8"))["images"]}
    path = table[P["train"]][0]
    if not os.path.exists(path):
        return
    train = names(path)
    for s in splits:
        if os.path.exists(table[s][0]) and names(table[s][0]) & train:
            print("WARNING: %d images of %s are also training images" % (len(names(table[s][0]) & train), s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--skip-coco", action="store_true")
    args = ap.parse_args()

    dataset = RUN["dataset"]
    mars_data.register_all(dataset)
    os.makedirs(args.out_dir, exist_ok=True)
    table = mars_data.split_table(dataset)
    classes = P["classes"]
    thing_cat = [classes.index(t) + 1 for t in P["thing_classes"]]
    stuff_cat = [i + 1 for i in range(len(classes)) if (i + 1) not in thing_cat]
    # Old checkpoints trained on the full AI4MARS train set must not be scored on the held-out val split.
    eval_splits = list(RUN.get("eval_splits") or P["eval_splits"])
    warn_training_images(table, eval_splits)
    dsname = {s: s for s in eval_splits}
    nmax = int(RUN.get("eval_max_images") or 0)
    if nmax:  # smoke tests: score only the first nmax images of each split
        for s in eval_splits:
            if os.path.exists(table[s][0]):
                dsname[s], sub_json = subset_split(s, table[s], nmax, args.out_dir)
                table[s] = (sub_json, table[s][1])

    cfg = build_cfg(weights=args.weights).clone()
    cfg.defrost()
    cfg.OUTPUT_DIR = args.out_dir
    head = cfg.MODEL.MASK_FORMER if ARCH == "mask2former" else cfg.MODEL.MaskDINO
    head.TEST.INSTANCE_ON = True
    head.TEST.SEMANTIC_ON = True  # query-marginal map, as for Mask DINO
    cfg.freeze()

    summary = {"run_config": RUN, "weights": args.weights, "coco": {}, "void_aware": {}, "subset_ap": {}, "extended": {}}
    sp = os.path.join(args.out_dir, "eval_summary.json")
    if os.path.exists(sp):
        summary.update({k: v for k, v in json.load(open(sp)).items() if k in ("coco", "void_aware", "subset_ap")})

    if not args.skip_coco:
        model = Trainer.build_model(cfg)
        model.eval()
        DetectionCheckpointer(model).resume_or_load(args.weights, resume=False)
        for split in eval_splits:
            gt_json = table[split][0]
            if not os.path.exists(gt_json):
                continue
            sd = os.path.join(args.out_dir, split)
            os.makedirs(sd, exist_ok=True)
            res = inference_on_dataset(model, build_detection_test_loader(cfg, dsname[split]),
                                       COCOEvaluator(dsname[split], output_dir=sd))
            summary["coco"][split] = {t: {k: float(v) for k, v in m.items()} for t, m in res.items()}
            preds = json.load(open(os.path.join(sd, "coco_instances_results.json")))
            summary["subset_ap"][split] = {"things": coco_eval_file(gt_json, preds, thing_cat),
                                           "stuff": coco_eval_file(gt_json, preds, stuff_cat)}
            if split in P["void_aware_splits"]:
                summary["void_aware"][split] = coco_eval_file(gt_json, void_aware_preds(dataset, split, gt_json, preds))
        del model
        torch.cuda.empty_cache()
        json.dump(summary, open(sp, "w"), indent=2)

    device = torch.device("cuda")
    predictor = DefaultPredictor(cfg)
    for split in eval_splits:
        if split == "s5mars_test_easy":
            continue  # derived from s5mars_test per-image arrays
        gt_json = table[split][0]
        if not os.path.exists(gt_json):
            continue
        print(f"[extended] {split}")
        arr = extended_pass(predictor, dataset, split, gt_json, device)
        np.savez_compressed(os.path.join(args.out_dir, f"perimage_{split}.npz"),
                            taus=np.array(TAUS), pq_thrs=np.array(PQ_THRS), classes=np.array(classes), **arr)
        summary["extended"][split] = summarize_extended(arr)
        if split == "s5mars_test":
            summary["extended"]["s5mars_test_easy"] = summarize_extended(arr, arr["difficulty"] == "easy")
        json.dump(summary, open(sp, "w"), indent=2)

    for split, e in summary["extended"].items():
        s = e["semantic"]
        p = e["panoptic"]
        print(f"{split:18s} mIoU tau.30={s['tau_0.30']['miou']:.2f} tau.10={s['tau_0.10']['miou']:.2f} "
              f"QM={s['query_marginal']['miou']:.2f} | PQ@.5={p['thr_0.50']['PQ']:.2f} "
              f"(th {p['thr_0.50']['PQ_th']:.2f} / st {p['thr_0.50']['PQ_st']:.2f})")
    print(f"Wrote {sp}")


if __name__ == "__main__":
    main()
