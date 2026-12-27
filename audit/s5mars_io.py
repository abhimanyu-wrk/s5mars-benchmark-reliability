"""Read S5Mars images, label maps, split lists and file-name metadata from the extracted folder or directly from the zip file.

Image names look like easy/0003ML0000000110100031E01_DXXX. According to the PDS interface specification of the camera
(SIS-SCI035-MSL), the fields are: sol (4 digits), camera (ML = left Mastcam, 34 mm; MR = right Mastcam, 100 mm), sequence
(6), command number in the sequence (3), counter (2) and identifier (5) of the camera data product, product type
(E = JPEG 4:2:2), GOP index, version, and processing code (D = decompressed, X = fill).
"""
import json
import os
import re
import zipfile

import cv2
import numpy as np

CLASSES = ["sky", "ridge", "soil", "sand", "bedrock", "rock", "rover", "trace", "hole"]  # label values 1-9, 0 = unlabeled
NAME = re.compile(r"^(\d{4})(M[LR])(\d{6})(\d{3})(\d{7})([A-Z])(\d)(\w)_")
MIN_AREA = 9  # px, smallest region that counts as an instance


def parse(name):
    m = NAME.match(name.split("/")[-1])
    return dict(sol=int(m[1]), camera=m[2], sequence=m[1] + m[2] + m[3])


class Data:
    """path: folder that contains images/, labels/ and split/ (S5Mars_data), or the zip file of the dataset."""

    def __init__(self, path):
        self.path, self.zip = path, None
        if zipfile.is_zipfile(path):
            self.zip = zipfile.ZipFile(path)
            first = next(n for n in self.zip.namelist() if "images/" in n)
            self.root = first[:first.index("images/")]

    def _bytes(self, rel):
        if self.zip:
            return self.zip.read(self.root + rel)
        with open(os.path.join(self.path, rel), "rb") as f:
            return f.read()

    def names(self):
        if self.zip:
            n = [x.split("images/", 1)[1] for x in self.zip.namelist() if x.startswith(self.root + "images/")]
        else:
            top = os.path.join(self.path, "images")
            n = [os.path.relpath(os.path.join(d, f), top).replace(os.sep, "/") for d, _, fs in os.walk(top) for f in fs]
        return sorted(x[:-4] for x in n if x.endswith(".jpg"))

    def image(self, name, flags=cv2.IMREAD_COLOR):
        return cv2.imdecode(np.frombuffer(self._bytes(f"images/{name}.jpg"), np.uint8), flags)

    def labels(self, name):
        m = cv2.imdecode(np.frombuffer(self._bytes(f"labels/{name}.png"), np.uint8), cv2.IMREAD_UNCHANGED)
        m = m if m.ndim == 2 else m[:, :, 0]
        return np.where((m >= 1) & (m <= 9), m, 0).astype(np.uint8)

    def lists(self, folder=None):
        out = {}
        for s in ("train", "val", "test"):
            if folder:
                with open(os.path.join(folder, s + ".json"), encoding="utf-8") as f:
                    out[s] = json.load(f)
            else:
                out[s] = json.loads(self._bytes(f"split/{s}.json"))
        return out


def instances(labels):
    """Connected regions per class as filled outer contours: [(class value, boolean mask)]."""
    out = []
    for c in range(1, 10):
        for k in cv2.findContours((labels == c).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
            if cv2.contourArea(k) >= MIN_AREA and len(k) >= 3:
                m = np.zeros(labels.shape, np.uint8)
                cv2.drawContours(m, [k], -1, 1, -1)
                out.append((c, m > 0))
    return out
