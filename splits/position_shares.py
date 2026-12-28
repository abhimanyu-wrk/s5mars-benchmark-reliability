"""Share of the test images taken near a rover position where training images were taken on another sol (standard library only).

  python position_shares.py [--split soldisjoint]
"""
import argparse
import collections
import csv
import json
import math
import os

a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
a.add_argument("--split", default="soldisjoint")
split = a.parse_args().split
HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "rover_positions.csv"), newline="") as f:
    R = {r["image"]: r for r in csv.DictReader(f)}
xy = lambda i: (float(R[i]["easting_m"]), float(R[i]["northing_m"])) if R[i]["easting_m"] else None


def names(part):
    with open(os.path.join(HERE, split, f"{part}.json")) as f:
        return [e.split("/")[-1][:22] for e in json.load(f)]


def shares(test, train, label):
    places = collections.defaultdict(set)
    for i in train:
        if xy(i):
            places[xy(i)].add(i[:4])
    near = [min((math.dist(xy(i), p) for p, sols in places.items() if sols - {i[:4]}), default=math.inf) if xy(i) else math.inf for i in test]
    print(f"{label} ({len(test)} test images):", ", ".join(f"{sum(d <= r for d in near)} within {r} m ({100 * sum(d <= r for d in near) / len(test):.1f}%)" for r in (1, 5, 10, 25, 50)))


T, V = names("test"), names("train")
shares(T, V, "all")
shares([i for i in T if not 55 <= int(i[:4]) <= 100], V, "without Rocknest")
exact = lambda x: [i for i in x if R[i]["position"] == "exact"]
shares(exact(T), exact(V), "published waypoints only")
