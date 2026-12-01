# SPDX-License-Identifier: GPL-3.0-or-later
# Cuts an anime character out of its background with the anime segmentation model (skytnt/anime-seg, isnetis.onnx, Apache 2.0).
#   python cutout.py --image in.png --out out.png
# Prints one line of JSON: {"out": "<path>"} or {"error": "..."}.
import argparse
import glob
import json
import os
import sys


def fail(message):
    print(json.dumps({"error": message}))
    sys.exit(1)


ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
try:
    import cv2
    import numpy as np
    import onnxruntime as ort
except ImportError as e:
    fail(f"A Python package is missing ({e}).")
hub = os.path.join(os.environ.get("HF_HOME") or os.path.join(os.path.expanduser("~"), ".cache", "huggingface"), "hub")
found = glob.glob(os.path.join(hub, "models--skytnt--anime-seg", "snapshots", "*", "isnetis.onnx"))
if not found:
    fail("The picture cutter (skytnt/anime-seg) is not downloaded.")
session = ort.InferenceSession(found[0], providers=["CPUExecutionProvider"])
bgr = cv2.imread(args.image, cv2.IMREAD_COLOR)
if bgr is None:
    fail("The picture could not be read.")
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
s = 1024
h0, w0 = rgb.shape[:2]
img = (rgb / 255.0).astype(np.float32)
h, w = (s, int(s * w0 / h0)) if h0 > w0 else (int(s * h0 / w0), s)
ph, pw = s - h, s - w
tmp = np.zeros([s, s, 3], dtype=np.float32)
tmp[ph // 2:ph // 2 + h, pw // 2:pw // 2 + w] = cv2.resize(img, (w, h))
tmp = np.expand_dims(np.transpose(tmp, (2, 0, 1)), 0)
mask = session.run(None, {"img": tmp})[0][0]
mask = np.transpose(mask, (1, 2, 0))[ph // 2:ph // 2 + h, pw // 2:pw // 2 + w]
mask = cv2.resize(mask, (w0, h0))
mask = np.clip((mask - 0.15) / 0.7, 0, 1)
alpha = (mask * 255).astype(np.uint8)
out = np.dstack([bgr, alpha])
cv2.imwrite(args.out, out)
print(json.dumps({"out": args.out}))
