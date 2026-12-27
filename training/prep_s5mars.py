"""S5Mars: official split files and conversion of the label maps to COCO polygons (one instance per connected component)."""
import concurrent.futures
import glob
import json
import os
import cv2
import numpy as np

# Verified S5Mars 9-class specification:
# Raw PNG pixel values are 1..9 for classes and 0 (or 255) for NULL/unlabeled.
# (Label.txt lists train_id = raw_pixel - 1 where 0 -> 255 NULL and 1..9 -> 0..8.)
S5MARS_CLASS_SPECS = [
    {"id": 1, "index": 0, "raw_val": 1, "name": "sky"},
    {"id": 2, "index": 1, "raw_val": 2, "name": "ridge"},
    {"id": 3, "index": 2, "raw_val": 3, "name": "soil"},
    {"id": 4, "index": 3, "raw_val": 4, "name": "sand"},
    {"id": 5, "index": 4, "raw_val": 5, "name": "bedrock"},
    {"id": 6, "index": 5, "raw_val": 6, "name": "rock"},
    {"id": 7, "index": 6, "raw_val": 7, "name": "rover"},
    {"id": 8, "index": 7, "raw_val": 8, "name": "trace"},
    {"id": 9, "index": 8, "raw_val": 9, "name": "hole"},
]

COCO_CATEGORIES = [{"id": c["id"], "name": c["name"]} for c in S5MARS_CLASS_SPECS]

def resolve_s5mars_root() -> str:
    candidates = [
        "/kaggle/input/s5marsdataset/S5Mars_data",
    ]
    for path in candidates:
        if os.path.isdir(path):
            return path
    matches = sorted(glob.glob("/kaggle/input/**/S5Mars_data", recursive=True))
    if matches:
        return matches[0]
    raise FileNotFoundError("Could not locate mounted S5Mars_data directory under /kaggle/input.")


def decode_s5mars_mask(mask_raw: np.ndarray) -> np.ndarray:
    """Maps raw S5Mars uint8 mask {0=NULL, 1..9=classes, 255=NULL} -> {0..8=classes, 255=NULL}."""
    if mask_raw.ndim == 3:
        mask_raw = mask_raw[:, :, 0]
    out = np.full(mask_raw.shape, 255, dtype=np.uint8)
    valid = (mask_raw >= 1) & (mask_raw <= 9)
    out[valid] = mask_raw[valid] - 1
    return out


def discover_all_pairs(s5mars_root: str) -> dict:
    """Returns dict mapping filename stem -> {'rel_img': 'easy/xxx.jpg', 'rel_lbl': 'easy/xxx.png', 'difficulty': 'easy'|'hard'}."""
    catalog = {}
    for diff in ("easy", "hard"):
        img_dir = os.path.join(s5mars_root, "images", diff)
        lbl_dir = os.path.join(s5mars_root, "labels", diff)
        assert os.path.isdir(img_dir) and os.path.isdir(lbl_dir), f"Missing {diff} dir under {s5mars_root}"
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            stem = os.path.splitext(fname)[0]
            lbl_path = os.path.join(lbl_dir, f"{stem}.png")
            if os.path.exists(lbl_path):
                catalog[stem] = {
                    "stem": stem,
                    "img_name": fname,
                    "rel_img": f"{diff}/{fname}",
                    "rel_lbl": f"{diff}/{stem}.png",
                    "difficulty": diff,
                }
    return catalog


def inspect_s5mars_dataset(s5mars_root: str, catalog: dict):
    print(f"Resolved S5Mars Root: {s5mars_root}")
    label_txt = os.path.join(s5mars_root, "Label.txt")
    if os.path.isfile(label_txt):
        print("\n=== S5Mars_data/Label.txt (post-shift train_id reference) ===")
        with open(label_txt, "r", encoding="utf-8") as f:
            print(f.read().strip())

    easy_items = [v for v in catalog.values() if v["difficulty"] == "easy"]
    hard_items = [v for v in catalog.values() if v["difficulty"] == "hard"]
    print(f"\n=== Discovered Paired Samples: {len(catalog):,} total (easy={len(easy_items):,}, hard={len(hard_items):,}) ===")

    for diff, subset in [("easy", easy_items[:15]), ("hard", hard_items[:15])]:
        raw_vals = set()
        null_ratios = []
        for item in subset:
            m = cv2.imread(os.path.join(s5mars_root, "labels", item["rel_lbl"]), cv2.IMREAD_UNCHANGED)
            raw_vals.update(int(v) for v in np.unique(m))
            cls_map = decode_s5mars_mask(m)
            null_ratios.append(float((cls_map == 255).mean() * 100.0))
        print(
            f"  • {diff:<5} (15-sample audit): raw PNG values={sorted(raw_vals)} | "
            f"mean unlabeled (raw=0) ratio={np.mean(null_ratios):.1f}%"
        )

    # Spatial sanity check: verify raw=1 ('sky') appears near top of frame on first easy image containing raw=1
    for item in easy_items[:20]:
        m = cv2.imread(os.path.join(s5mars_root, "labels", item["rel_lbl"]), cv2.IMREAD_UNCHANGED)
        if np.any(m == 1):
            ys, _ = np.where(m == 1)
            assert ys.mean() < m.shape[0] * 0.55, f"Unexpected vertical center for sky (raw=1): {ys.mean()}"
            print(f"Spatial label check passed on {item['stem']}: raw=1 ('sky') mean_y={ys.mean():.1f} / {m.shape[0]}")
            break


def resolve_or_build_splits(catalog: dict, s5mars_root: str) -> dict:
    """Published lists from the split folder of the dataset (repeated entries removed), or the lists that prep_overlap_lists.py wrote."""
    splits_dst = "/kaggle/working/s5mars_splits.json"
    if os.path.exists(splits_dst):
        with open(splits_dst, "r", encoding="utf-8") as f:
            data = json.load(f)
        print(f"Loaded {splits_dst}: {data['source']}")
        return data

    splits = {}
    for k in ("train", "val", "test"):
        with open(os.path.join(s5mars_root, "split", f"{k}.json"), "r", encoding="utf-8") as f:
            splits[k] = sorted({e.split("/")[-1] for e in json.load(f)})
        assert all(x in catalog for x in splits[k]), f"images of the {k} list are missing"
    assert [len(splits[k]) for k in ("train", "val", "test")] == [4997, 200, 800], {k: len(v) for k, v in splits.items()}
    splits["test_easy"] = [x for x in splits["test"] if catalog[x]["difficulty"] == "easy"]
    splits["test_hard"] = [x for x in splits["test"] if catalog[x]["difficulty"] == "hard"]
    payload = {"source": "official_s5mars_benchmark_split", "splits": splits}
    with open(splits_dst, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(
        f"Published S5Mars lists: train={len(splits['train']):,}, val={len(splits['val']):,}, "
        f"test={len(splits['test']):,} (easy={len(splits['test_easy']):,}, hard={len(splits['test_hard']):,})"
    )
    return payload


def cached_for(json_path: str, stems: list) -> bool:
    """True if the file exists and holds exactly these images (a file of another list is rebuilt)."""
    if not os.path.exists(json_path):
        return False
    with open(json_path, "r", encoding="utf-8") as f:
        return [os.path.splitext(os.path.basename(im["file_name"]))[0] for im in json.load(f)["images"]] == list(stems)


def _process_s5_item(task):
    img_id, item, s5mars_root = task
    lbl_path = os.path.join(s5mars_root, "labels", item["rel_lbl"])
    mask_raw = cv2.imread(lbl_path, cv2.IMREAD_UNCHANGED)
    if mask_raw is None:
        return None

    cls_map = decode_s5mars_mask(mask_raw)
    h, w = cls_map.shape[:2]
    img_entry = {
        "id": img_id,
        "file_name": item["rel_img"],
        "height": int(h),
        "width": int(w),
        "difficulty": item["difficulty"],
    }
    poly_items = []

    for cls_idx in range(9):
        cat_id = cls_idx + 1
        binary = (cls_map == cls_idx).astype(np.uint8)
        if int(binary.sum()) < 9:
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < 9.0 or len(cnt) < 3:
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


def build_s5mars_coco_json(stems: list, catalog: dict, s5mars_root: str, out_path: str, split_label: str):
    tasks = [(img_id, catalog[stem], s5mars_root) for img_id, stem in enumerate(stems, start=1) if stem in catalog]
    images, annotations = [], []
    ann_id = 1
    num_workers = min(4, os.cpu_count() or 2)

    with concurrent.futures.ProcessPoolExecutor(max_workers=num_workers) as ex:
        for res in ex.map(_process_s5_item, tasks, chunksize=64):
            if res is None:
                continue
            img_entry, poly_items = res
            images.append(img_entry)
            for p_item in poly_items:
                p_item["id"] = ann_id
                annotations.append(p_item)
                ann_id += 1

    coco_dict = {
        "info": {
            "description": f"S5Mars Curiosity Mastcam ({split_label}) COCO Polygon Dataset",
            "version": "1.0",
        },
        "licenses": [{"id": 1, "name": "Research-Use"}],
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
        data["info"] = {"description": f"S5Mars ({split_label})", "version": "1.0"}
        changed = True
    if "licenses" not in data:
        data["licenses"] = [{"id": 1, "name": "Research-Use"}]
        changed = True
    if changed:
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(data, f)


s5mars_root = resolve_s5mars_root()
with open("/kaggle/working/s5mars_root_path.txt", "w", encoding="utf-8") as f:
    f.write(s5mars_root)

pair_catalog = discover_all_pairs(s5mars_root)
inspect_s5mars_dataset(s5mars_root, pair_catalog)
split_payload = resolve_or_build_splits(pair_catalog, s5mars_root)
splits_map = split_payload["splits"]

json_targets = [
    ("train",     "s5mars_train_coco.json"),
    ("val",       "s5mars_val_coco.json"),
    ("test",      "s5mars_test_coco.json"),
    ("test_easy", "s5mars_test_easy_coco.json"),
]

print("\n=== Caching / Restoring S5Mars COCO Polygon JSONs ===")
for split_key, json_name in json_targets:
    dst_json = os.path.join("/kaggle/working", json_name)
    if not cached_for(dst_json, splits_map[split_key]):
        print(f"Converting S5Mars '{split_key}' ({len(splits_map[split_key]):,} masks) -> {dst_json} ...")
        build_s5mars_coco_json(splits_map[split_key], pair_catalog, s5mars_root, dst_json, split_key)
    else:
        print(f"Already cached in workspace: {dst_json}")
    ensure_coco_metadata_keys(dst_json, split_key)


# Only the published lists or the lists of the overlap experiment (prep_overlap_lists.py).
assert split_payload["source"] == "official_s5mars_benchmark_split" or split_payload["source"].startswith("overlap_"), split_payload["source"]
