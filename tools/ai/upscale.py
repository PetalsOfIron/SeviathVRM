# SPDX-License-Identifier: GPL-3.0-or-later
# Makes a picture of a character sharper and bigger with Real-ESRGAN (anime model, BSD-3, free for any use), so the textures made from it are crisp.
#   python upscale.py --image cutout.png --out big.png [--scale 2]
# A see-through background is kept (the alpha is resized on its own). Works in tiles, so it fits in 8 GB of video memory.
# Prints {"out": path, "size": [w, h]} or {"error": "..."}.
import argparse
import json
import os
import sys


def fail(message):
    print(json.dumps({"error": message}))
    sys.exit(1)


ap = argparse.ArgumentParser()
ap.add_argument("--image", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--scale", type=float, default=2.0)
ap.add_argument("--model", default="")
args = ap.parse_args()
try:
    import cv2
    import numpy as np
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader
except ImportError as e:
    fail(f"A Python package is missing ({e}).")
root = os.environ.get("SEVIATH_AI_ROOT") or os.path.join(os.path.expanduser("~"), "SeviathAI")
weights = args.model or os.path.join(root, "models", "upscale", "RealESRGAN_x4plus_anime_6B.pth")
if not os.path.isfile(weights):
    fail(f"The upscaler weights are not at {weights}.")
if not torch.cuda.is_available():
    fail("No NVIDIA graphics card was found for PyTorch (CUDA).")
im = cv2.imread(args.image, cv2.IMREAD_UNCHANGED)
if im is None:
    fail("The picture could not be read.")
alpha = im[:, :, 3] if im.ndim == 3 and im.shape[2] == 4 else None
bgr = im[:, :, :3] if im.ndim == 3 else cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
if alpha is not None:
    # the colour under the see-through part: the nearest opaque colour, so the model does not see a hard edge against black
    valid = alpha > 8
    inv = (~valid).astype(np.uint8)
    _, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(valid)
    if len(ys):
        table = np.zeros((labels.max() + 1, 3), np.uint8)
        table[labels[ys, xs]] = bgr[ys, xs]
        filled = table[labels]
        filled[valid] = bgr[valid]
        bgr = filled
model = ModelLoader().load_from_file(weights)
if not isinstance(model, ImageModelDescriptor):
    fail("The upscaler file is not an image model.")
model.cuda().eval()
x = torch.from_numpy(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float().div(255).unsqueeze(0).cuda()
tile, pad = 384, 16
_, _, H, W = x.shape
sc = model.scale
out = torch.zeros((1, 3, H * sc, W * sc), dtype=torch.float32)
with torch.no_grad():
    for ty in range(0, H, tile):
        for tx in range(0, W, tile):
            y0, x0 = max(ty - pad, 0), max(tx - pad, 0)
            y1, x1 = min(ty + tile + pad, H), min(tx + tile + pad, W)
            patch = model(x[:, :, y0:y1, x0:x1].half() if False else x[:, :, y0:y1, x0:x1])
            cy, cx = (ty - y0) * sc, (tx - x0) * sc
            h = min(tile, H - ty) * sc
            w = min(tile, W - tx) * sc
            out[:, :, ty * sc:ty * sc + h, tx * sc:tx * sc + w] = patch[:, :, cy:cy + h, cx:cx + w].clamp(0, 1).cpu()
            torch.cuda.empty_cache()
res = (out[0].permute(1, 2, 0).numpy() * 255.0).round().astype(np.uint8)
res = cv2.cvtColor(res, cv2.COLOR_RGB2BGR)
# the asked size (the model makes 4x): a smooth reduction keeps the lines clean
ratio = args.scale / sc
if abs(ratio - 1.0) > 1e-3:
    res = cv2.resize(res, (int(round(W * args.scale)), int(round(H * args.scale))), interpolation=cv2.INTER_AREA if ratio < 1 else cv2.INTER_CUBIC)
if alpha is not None:
    a = cv2.resize(alpha, (res.shape[1], res.shape[0]), interpolation=cv2.INTER_CUBIC)
    res = np.dstack([res, a])
cv2.imwrite(args.out, res)
print(json.dumps({"out": args.out, "size": [res.shape[1], res.shape[0]]}))
