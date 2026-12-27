"""Compares the shapes of a model with those of its pretrained checkpoint. Stops if more than 0.5% of the parameters do not fit.

Run it in the Mask DINO or Mask2Former checkout after setup and data preparation (one GPU). The runs started on 26 December 2026
or later used this check before training. For the runs of the first series it fails: 85 tensors do not fit (see README.md).
"""
import pickle
import sys

import torch

sys.argv = ["x"]
from train_mars import Trainer, build_cfg
import mars_data

mars_data.register_all("s5mars")
cfg = build_cfg()
model = Trainer.build_model(cfg).state_dict()
w = cfg.MODEL.WEIGHTS
ck = pickle.load(open(w, "rb")) if w.endswith(".pkl") else torch.load(w, map_location="cpu", weights_only=False)
ck = ck.get("model", ck)
shape = lambda v: tuple(v.shape)
count = lambda keys: sum(model[k].numel() for k in keys)
other = [k for k in model if k in ck and shape(model[k]) != shape(ck[k])]
missing = [k for k in model if k not in ck]      # Mask2Former: query_feat, which its loader fills from the old name static_query
print("tensors %d | other shape %d (%d params) | not in file %d (%d params) | all params %d" % (len(model), len(other), count(other), len(missing), count(missing), count(model)))
print("other shape:", [(k, shape(ck[k]), shape(model[k])) for k in other][:40])
print("not in file:", missing[:40])
lost = other + [k for k in missing if "query_feat" not in k]
assert count(lost) / count(model) < 0.005, "checkpoint does not match the model"
