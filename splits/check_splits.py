#!/usr/bin/env python3
"""Verify the corrected S5Mars split files (standard library only).

  python check_splits.py                              checks every split folder next to this script
  python check_splits.py --official PATH/split        also reports the same counts for the official lists
  python check_splits.py --images PATH/S5Mars_data    also checks that every listed image and label exists

Checks: no entry repeated within a list; no image in two lists; 6,000 distinct images in total; for 'soldisjoint' also no
sol, no scene group and no verified image match (scene_links.csv) shared by two lists. For 'overlap': equal length of the three
training lists, and no list shares an image with the test half it is scored on. Exit code 1 if any check fails.
"""
import argparse, csv, itertools, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = ("train", "val", "test")


def sol(entry):
    return entry.split("/")[-1][:4]


def report(name, folder, links, groups):
    sp = {p: json.load(open(os.path.join(folder, p + ".json"))) for p in PARTS}
    s = {p: set(v) for p, v in sp.items()}
    where = {}
    for p in PARTS:
        for e in s[p]:
            where.setdefault(e, set()).add(p)
    bad = {"repeated entries": sum(len(sp[p]) - len(s[p]) for p in PARTS), "distinct images missing": 6000 - len(where)}
    for a, b in itertools.combinations(PARTS, 2):
        bad[f"images in {a} and {b}"] = len(s[a] & s[b])
        bad[f"sols in {a} and {b}"] = len({sol(e) for e in s[a]} & {sol(e) for e in s[b]})
        bad[f"scene groups in {a} and {b}"] = len({groups[e] for e in s[a]} & {groups[e] for e in s[b]})
    bad["verified matches across lists"] = sum(1 for x, y in links if any(p != q for p in where.get(x, ()) for q in where.get(y, ())))
    print(f"{name}: " + ", ".join(f"{p} {len(sp[p])}" for p in PARTS))
    for k, v in bad.items():
        print(f"   {k:34s} {v}")
    need = [k for k in bad if name == "soldisjoint" or not k.startswith(("sols", "scene", "verified"))]
    return all(bad[k] == 0 for k in need), where


def overlap(links):
    n = ("clean", "seen1", "seen2", "even1", "even2", "val", "test_h1", "test_h2")
    L = {k: json.load(open(os.path.join(HERE, "overlap", k + ".json"))) for k in n}; s = {k: set(v) for k, v in L.items()}
    base = {k: set(json.load(open(os.path.join(HERE, "soldisjoint", k + ".json")))) for k in PARTS}
    sols = lambda k: {sol(e) for e in s[k]}
    cam = lambda k: (sum(e.startswith("hard") for e in s[k]), sum(e.split("/")[1][4:6] == "ML" for e in s[k]))
    c = {"no repeated entries": all(len(L[k]) == len(s[k]) for k in n), "clean and val as in soldisjoint": s["clean"] == base["train"] and s["val"] == base["val"],
         "halves add up to the soldisjoint test list": s["test_h1"] | s["test_h2"] == base["test"] and not s["test_h1"] & s["test_h2"],
         "training lists of equal length": len({len(s[k]) for k in n[:5]}) == 1,
         "seen1, even1 = part of clean + half 1; seen2, even2 = part of clean + half 2": all(s[a + h] - s["clean"] == s["test_h" + h] for a in ("seen", "even") for h in "12"),
         "even1, even2: number of sols within 10 of the clean list": all(abs(len(sols(k)) - len(sols("clean"))) <= 10 for k in ("even1", "even2")),
         "validation shares no sol with training or test": not any(sols("val") & sols(k) for k in n if k != "val"),
         "clean shares no sol and no match with the test images": not sols("clean") & (sols("test_h1") | sols("test_h2")) and not any((x in s["clean"]) != (y in s["clean"]) and (x in base["test"] or y in base["test"]) for x, y in links)}
    print("overlap: " + ", ".join(f"{k} {len(s[k])}" for k in n)); print("   images in hard/, left camera:", {k: cam(k) for k in n[:5]}); print("   sols:", {k: len(sols(k)) for k in n})
    for k, v in c.items():
        print(f"   {'ok  ' if v else 'FAIL'} {k}")
    return all(c.values())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--official"); ap.add_argument("--images"); a = ap.parse_args()
    links = [(r["image_a"], r["image_b"]) for r in csv.DictReader(open(os.path.join(HERE, "scene_links.csv")))]
    groups = json.load(open(os.path.join(HERE, "scene_groups.json"))); ok = True
    if a.official:
        report("official (for reference)", a.official, links, groups)
    for n in ("dedup", "dedup_tail", "soldisjoint"):
        good, where = report(n, os.path.join(HERE, n), links, groups)
        if a.images:
            miss = [e for e in where if not (os.path.exists(f"{a.images}/images/{e}.jpg") and os.path.exists(f"{a.images}/labels/{e}.png"))]
            print("   files missing", len(miss)); good &= not miss
        print("   " + ("PASS" if good else "FAIL")); ok &= good
    good = overlap(links); print("   " + ("PASS" if good else "FAIL")); ok &= good
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
