"""Lists of the overlap experiment: writes s5mars_splits.json, which prep_s5mars.py then uses instead of the official lists.

Usage: python prep_overlap_lists.py clean|seen1|seen2|even1|even2
The test list holds both halves. Except for 'clean', one half is part of the training list, so the AP over the whole list is not a
test result. score_overlap.py scores the halves separately.
"""
import json
import os
import sys

name = sys.argv[1]
assert name in ("clean", "seen1", "seen2", "even1", "even2"), name
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "splits", "overlap")
L = {k: sorted(x.split("/")[-1] for x in json.load(open(os.path.join(D, k + ".json")))) for k in (name, "val", "test_h1", "test_h2")}
splits = {"train": L[name], "val": L["val"], "test": sorted(L["test_h1"] + L["test_h2"]), "test_easy": [], "test_hard": []}
assert [len(splits[k]) for k in ("train", "val", "test")] == [4901, 300, 799]
json.dump({"source": "overlap_" + name, "splits": splits}, open("/kaggle/working/s5mars_splits.json", "w"))
print("lists of the overlap experiment:", name)
