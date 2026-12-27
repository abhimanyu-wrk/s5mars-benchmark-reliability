"""SynMars-TW: conversion of the label maps to COCO polygons."""
import concurrent.futures
import glob
import json
import os
import shutil
import cv2
import numpy as np

# Official SynMars-TW 8-class specification (matches SynMars-TW/labels.txt & CVIR-Lab syn_rover.py)
SYNMARS_CLASS_SPECS = [
    {"id": 1, "index": 0, "name": "big rock",   "rgb": (255, 255, 0)},
    {"id": 2, "index": 1, "name": "small rock", "rgb": (255, 150, 0)},
    {"id": 3, "index": 2, "name": "gravel",     "rgb": (255, 0, 0)},
    {"id": 4, "index": 3, "name": "bedrock",    "rgb": (0, 255, 0)},
    {"id": 5, "index": 4, "name": "ridge",      "rgb": (255, 190, 255)},
    {"id": 6, "index": 5, "name": "sand",       "rgb": (0, 255, 255)},
    {"id": 7, "index": 6, "name": "soil",       "rgb": (0, 0, 255)},
    {"id": 8, "index": 7, "name": "sky",        "rgb": (102, 102, 102)},
]

COCO_CATEGORIES = [{"id": c["id"], "name": c["name"]} for c in SYNMARS_CLASS_SPECS]

# Precompute exact 24-bit BGR -> contiguous class index [0..7] LUT (255 = ignore/unlabeled)
BGR_PACKED_LUT = np.full(1 << 24, 255, dtype=np.uint8)
GRAY_LUT = np.full(256, 255, dtype=np.uint8)
for spec in SYNMARS_CLASS_SPECS:
    r, g, b = spec["rgb"]
    packed_bgr = (b << 16) | (g << 8) | r
    BGR_PACKED_LUT[packed_bgr] = spec["index"]
    # Exact OpenCV BGR->GRAY luminance value for 24-bit palette PNGs loaded in grayscale
    gray_val = int(cv2.cvtColor(np.uint8([[[b, g, r]]]), cv2.COLOR_BGR2GRAY)[0, 0])
    spec["cv2_gray"] = gray_val
    GRAY_LUT[gray_val] = spec["index"]


def resolve_synmars_root() -> str:
    candidates = [
        "/kaggle/input/synmars-tw/SynMars-TW",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    matches = sorted(glob.glob("/kaggle/input/**/SynMars-TW", recursive=True))
    if matches:
        return matches[0]
    raise FileNotFoundError("Could not locate mounted SynMars-TW directory under /kaggle/input.")


def resolve_split_dirs(synmars_root: str, split_key: str):
    img_dir = os.path.join(synmars_root, "images", split_key)
    for ann_sub in (f"{split_key}_24", split_key):
        ann_dir = os.path.join(synmars_root, "annotations", ann_sub)
        if os.path.isdir(ann_dir):
            return img_dir, ann_dir
    raise FileNotFoundError(f"Annotation directory not found for split '{split_key}' under {synmars_root}")


def decode_synmars_mask(mask_raw: np.ndarray) -> np.ndarray:
    """Maps a 24-bit BGR palette mask or 8-bit grayscale mask to class indices {0..7, 255}."""
    if mask_raw.ndim == 3:
        bgr = mask_raw[:, :, :3].astype(np.int32)
        packed = (bgr[:, :, 0] << 16) | (bgr[:, :, 1] << 8) | bgr[:, :, 2]
        return BGR_PACKED_LUT[packed]
    uniq = np.unique(mask_raw)
    if np.all((uniq <= 7) | (uniq == 255)):
        return mask_raw.astype(np.uint8)
    if np.all(((uniq >= 1) & (uniq <= 8)) | (uniq == 255)):
        out = np.full_like(mask_raw, 255, dtype=np.uint8)
        valid = (mask_raw >= 1) & (mask_raw <= 8)
        out[valid] = mask_raw[valid] - 1
        return out
    return GRAY_LUT[mask_raw]


def inspect_synmars_dataset(synmars_root: str):
    print(f"Resolved SynMars-TW Root: {synmars_root}\n")
    print("=== Directory Tree & File Counts ===")
    for top in sorted(os.listdir(synmars_root)):
        top_path = os.path.join(synmars_root, top)
        if os.path.isfile(top_path):
            print(f"  ├── {top} ({os.path.getsize(top_path)} bytes)")
        elif os.path.isdir(top_path):
            print(f"  ├── {top}/")
            for sub in sorted(os.listdir(top_path)):
                sub_path = os.path.join(top_path, sub)
                if os.path.isdir(sub_path):
                    n_files = sum(1 for f in os.listdir(sub_path) if not f.startswith("."))
                    print(f"  │     ├── {sub}/ ({n_files:,} files)")

    labels_txt = os.path.join(synmars_root, "labels.txt")
    if os.path.isfile(labels_txt):
        print("\n=== Official labels.txt ===")
        with open(labels_txt, "r", encoding="utf-8") as f:
            print(f.read().strip())

    expected_counts = {"training": 17000, "validation": 2000, "testing": 2000}
    print("\n=== Split Verification & Sample Mask Pixel Audit ===")
    for split_key, exp_n in expected_counts.items():
        img_dir, ann_dir = resolve_split_dirs(synmars_root, split_key)
        imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        anns = sorted(f for f in os.listdir(ann_dir) if f.lower().endswith(".png"))
        route_prefixes = sorted({ "_".join(f.split("_")[:2]) for f in anns[:200] + anns[-200:] })
        print(
            f"  • {split_key:<10}: {len(imgs):>6,} images | {len(anns):>6,} masks "
            f"(expected {exp_n:,}) | sample route prefixes: {route_prefixes[:6]}"
        )
        assert len(imgs) == exp_n and len(anns) == exp_n, (
            f"Expected {exp_n} pairs for {split_key}, found {len(imgs)} images and {len(anns)} masks"
        )

        # Inspect unique grayscale & RGB pixel values across sample masks
        obs_gray = set()
        obs_classes = set()
        unmapped_pixels = 0
        for sample_name in anns[:15]:
            sample_path = os.path.join(ann_dir, sample_name)
            m_gray = cv2.imread(sample_path, cv2.IMREAD_GRAYSCALE)
            m_raw = cv2.imread(sample_path, cv2.IMREAD_UNCHANGED)
            obs_gray.update(int(v) for v in np.unique(m_gray))
            cls_map = decode_synmars_mask(m_raw)
            obs_classes.update(int(v) for v in np.unique(cls_map) if v != 255)
            unmapped_pixels += int((cls_map == 255).sum())

        print(f"    - Unique cv2 grayscale values (15 samples): {sorted(obs_gray)}")
        print(
            f"    - Decoded class indices (15 samples): {sorted(obs_classes)} -> "
            f"{[SYNMARS_CLASS_SPECS[i]['name'] for i in sorted(obs_classes)]} "
            f"(unmapped pixels: {unmapped_pixels})"
        )

    print("\n=== Verified 8-Class Bijective Mapping Table ===")
    for s in SYNMARS_CLASS_SPECS:
        print(
            f"  cat_id={s['id']} (idx={s['index']}) | {s['name']:<11} | "
            f"RGB={str(s['rgb']):<15} | cv2_grayscale={s['cv2_gray']}"
        )


def _process_mask_item(task):
    img_id, mask_name, ann_dir, img_dir = task
    stem = os.path.splitext(mask_name)[0]
    img_file = None
    for ext in (".png", ".PNG", ".jpg", ".JPG", ".jpeg"):
        cand = f"{stem}{ext}"
        if os.path.exists(os.path.join(img_dir, cand)):
            img_file = cand
            break
    if img_file is None:
        return None

    mask_raw = cv2.imread(os.path.join(ann_dir, mask_name), cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        return None

    cls_map = decode_synmars_mask(mask_raw)
    h, w = cls_map.shape[:2]
    img_entry = {"id": img_id, "file_name": img_file, "height": int(h), "width": int(w)}
    poly_items = []

    for cls_idx in range(8):
        cat_id = cls_idx + 1
        binary = (cls_map == cls_idx).astype(np.uint8)
        if int(binary.sum()) < 4:
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 4.0 or len(cnt) < 3:
                continue
            poly = cnt.flatten().astype(float).tolist()
            if len(poly) < 6:
                continue
            x, y, bw, bh = cv2.boundingRect(cnt)
            if bw <= 0 or bh <= 0:
                continue
            poly_items.append({
                "image_id": img_id,
                "category_id": int(cat_id),
                "segmentation": [poly],
                "area": area,
                "bbox": [float(x), float(y), float(bw), float(bh)],
                "iscrowd": 0,
            })

    return img_entry, poly_items


def build_synmars_coco_json(ann_dir: str, img_dir: str, out_path: str, split_label: str):
    mask_files = sorted(f for f in os.listdir(ann_dir) if f.lower().endswith(".png"))
    tasks = [(img_id, fname, ann_dir, img_dir) for img_id, fname in enumerate(mask_files, start=1)]

    images, annotations = [], []
    ann_id = 1
    num_workers = min(4, os.cpu_count() or 2)

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as ex:
        for res in ex.map(_process_mask_item, tasks, chunksize=128):
            if res is None:
                continue
            img_entry, poly_items = res
            images.append(img_entry)
            for item in poly_items:
                item["id"] = ann_id
                annotations.append(item)
                ann_id += 1

    coco_dict = {
        "info": {
            "description": f"SynMars-TW ({split_label}) Instance/Terrain Polygon Dataset",
            "version": "1.0",
        },
        "licenses": [{"id": 1, "name": "Apache-2.0"}],
        "images": images,
        "annotations": annotations,
        "categories": COCO_CATEGORIES,
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(coco_dict, f)
    print(f"Saved {out_path}: {len(images):,} images, {len(annotations):,} polygon annotations.")


def ensure_coco_metadata_keys(json_path: str, split_label: str):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    changed = False
    if "info" not in data:
        data["info"] = {"description": f"SynMars-TW ({split_label})", "version": "1.0"}
        changed = True
    if "licenses" not in data:
        data["licenses"] = [{"id": 1, "name": "Apache-2.0"}]
        changed = True
    if changed:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f)
        print(f"Repaired 'info'/'licenses' keys in {json_path}")


synmars_root = resolve_synmars_root()
inspect_synmars_dataset(synmars_root)

# Save resolved root path for downstream scripts
with open("/kaggle/working/synmars_root_path.txt", "w", encoding="utf-8") as f:
    f.write(synmars_root)

split_targets = [
    ("training",   "synmars_train_coco.json"),
    ("validation", "synmars_val_coco.json"),
    ("testing",    "synmars_test_coco.json"),
]

print("\n=== Caching / Restoring SynMars-TW COCO Polygon JSONs ===")
for split_key, json_name in split_targets:
    dst_json = os.path.join("/kaggle/working", json_name)
    if not os.path.exists(dst_json):
        img_dir, ann_dir = resolve_split_dirs(synmars_root, split_key)
        print(f"⏳ Converting {split_key} masks -> {dst_json} ...")
        build_synmars_coco_json(ann_dir, img_dir, dst_json, split_key)
    else:
        print(f"Already cached in workspace: {dst_json}")
    ensure_coco_metadata_keys(dst_json, split_key)
