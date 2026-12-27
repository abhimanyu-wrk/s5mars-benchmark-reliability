"""Split hygiene: duplicate entries inside a split, images shared by two splits, and shared groups.

A group is any key that makes images dependent, such as the acquisition day (sol), scene, site or patient. Shared
groups are not an error in themselves, but absolute scores are then optimistic for new groups.
"""
import itertools
import json
import os
import re
from collections import Counter


def stem(name):
    """Base name without folder and extension; paths with either slash are accepted."""
    return os.path.splitext(name.replace("\\", "/").rsplit("/", 1)[-1])[0]


def read_split(path):
    """Image names from a text file (one per line), a JSON list, or a COCO JSON file."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if text.lstrip()[:1] not in "[{":
        return [ln.strip() for ln in text.splitlines() if ln.strip()]
    data = json.loads(text)
    if isinstance(data, dict):
        if "images" not in data:
            raise ValueError("%s is a JSON object without 'images'; pass one file per split" % path)
        return [im["file_name"] for im in data["images"]]
    return list(data)


def check_splits(splits, group_pattern=None):
    """Compare splits by image stem. splits: {split name: list of image names}.

    Returns per split the entries, unique images and duplicated stems; per pair of splits the shared stems; and, if
    group_pattern is given (regex; first group is the key), the shared groups and how many images lie in them.
    """
    stems = {k: [stem(n) for n in v] for k, v in splits.items()}
    uniq = {k: set(v) for k, v in stems.items()}
    out = dict(splits={k: dict(entries=len(v), unique=len(uniq[k]),
                               duplicates=sorted(s for s, c in Counter(v).items() if c > 1))
                       for k, v in stems.items()}, overlap={}, groups={})
    for a, b in itertools.combinations(splits, 2):
        out["overlap"]["%s & %s" % (a, b)] = sorted(uniq[a] & uniq[b])
    if group_pattern is None:
        return out
    group, unmatched = {}, 0
    for k, v in uniq.items():
        group[k] = {}
        for s in v:
            m = re.search(group_pattern, s)
            if m is None:
                unmatched += 1
                continue
            group[k].setdefault(m.group(1) if m.groups() else m.group(0), []).append(s)
    for a, b in itertools.combinations(splits, 2):
        shared = set(group[a]) & set(group[b])
        out["groups"]["%s & %s" % (a, b)] = {
            "shared": len(shared), "in_" + a: len(group[a]), "in_" + b: len(group[b]),
            "images_of_%s_in_shared" % a: sum(len(group[a][g]) for g in shared),
            "images_of_%s_in_shared" % b: sum(len(group[b][g]) for g in shared)}
    out["names_without_group"] = unmatched
    return out
