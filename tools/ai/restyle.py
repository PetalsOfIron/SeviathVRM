# SPDX-License-Identifier: GPL-3.0-or-later
# Restyles a VRoid-style VRM (a template with the rig, the face shapes and the swaying hair, skirt and bust already in it) so that its hair,
# skin, eyes and dress have the colours of a picture of a character. The mesh, the bones, the springs and the expressions are not touched:
# only the textures and the colours of the materials change, so face, body and hand tracking and the sway work as in the template.
#   python restyle.py --template Emi1.0.vrm --picture cutout.png --out out.vrm [--name "Mia"]
# The picture is a PNG with a see-through background (the character cut out). Prints {"out": path, "colors": {...}} or {"error": "..."}.
import argparse
import json
import struct
import sys


def fail(message):
    print(json.dumps({"error": message}))
    sys.exit(1)


try:
    import cv2
    import numpy as np
except ImportError as e:
    fail(f"A Python package is missing ({e}).")


def read_glb(data):
    if data[:4] != b"glTF":
        fail("The template is not a GLB/VRM file.")
    pos, doc, binary = 12, None, b""
    while pos < len(data):
        n, kind = struct.unpack("<II", data[pos:pos + 8])
        chunk = data[pos + 8:pos + 8 + n]
        if kind == 0x4E4F534A:
            doc = json.loads(chunk)
        elif kind == 0x004E4942:
            binary = chunk
        pos += 8 + n
    return doc, binary


def write_glb(doc, binary):
    js = json.dumps(doc, separators=(",", ":")).encode()
    js += b" " * (-len(js) % 4)
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return b"glTF" + struct.pack("<II", 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(binary), 0x004E4942) + binary


# ---------------------------------------------------------------- colours of the picture
def lab_of(rgb):
    px = np.uint8([[[rgb[2], rgb[1], rgb[0]]]])
    return cv2.cvtColor(px, cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def picture_colors(path):
    im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if im is None or im.ndim < 3 or im.shape[2] < 4:
        fail("The picture needs a see-through background (a cut-out character).")
    bgr, alpha = im[:, :, :3], im[:, :, 3]
    ys, xs = np.where(alpha > 128)
    if len(ys) < 1000:
        fail("The picture has no character in it.")
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    H = y1 - y0
    solid = alpha > 200
    ycc = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    skin = (ycc[:, :, 1] >= 135) & (ycc[:, :, 1] <= 173) & (ycc[:, :, 2] >= 77) & (ycc[:, :, 2] <= 125) & (hsv[:, :, 1] > 25) & solid
    # the middle of the head: the middle of the figure's pixels in the top fifth
    top = solid.copy()
    top[int(y0 + 0.2 * H):] = False
    tys, txs = np.where(top)
    cx = int(np.median(txs)) if len(txs) else (x0 + x1) // 2
    head_w = max(int(0.09 * H), 20)

    def region(a, b, half_w, mask):
        m = np.zeros_like(mask)
        m[int(y0 + a * H):int(y0 + b * H), max(cx - half_w, 0):cx + half_w] = True
        return m & mask

    def median_rgb(mask):
        px = bgr[mask]
        if len(px) == 0:
            return None
        b, g, r = np.median(px, axis=0)
        return [int(r), int(g), int(b)]

    out = {}
    hair_rows = region(0.0, 0.05, head_w, solid)
    out["hair"] = median_rgb(hair_rows) if hair_rows.sum() > 100 else None
    s = region(0.09, 0.2, head_w, skin)
    out["skin"] = median_rgb(s) if s.sum() > 150 else None
    # the eyes: the most colourful pixels of the face that are neither skin nor white
    face = region(0.08, 0.2, head_w, solid & ~skin)
    sat = hsv[:, :, 1].astype(np.float32) * face
    cand = face & (hsv[:, :, 1] > 80) & (hsv[:, :, 2] > 70)
    if cand.sum() > 25:
        px = bgr[cand]
        sv = hsv[cand][:, 1]
        keep = px[sv >= np.percentile(sv, 50)]
        b, g, r = np.median(keep, axis=0)
        out["eye"] = [int(r), int(g), int(b)]
    else:
        out["eye"] = None
    # the dress: the chest to the hips, in the middle, without skin
    # not hair: hair hangs beside the body and would be taken for the dress
    hair_like = np.zeros(solid.shape, bool)
    if out["hair"]:
        hr = np.array([out["hair"][2], out["hair"][1], out["hair"][0]], np.float32)
        hair_like = np.linalg.norm(bgr.astype(np.float32) - hr, axis=2) < 38
    skin_like = skin.copy()
    if out["skin"]:
        sr = np.array([out["skin"][2], out["skin"][1], out["skin"][0]], np.float32)
        skin_like = np.linalg.norm(bgr.astype(np.float32) - sr, axis=2) < 45  # gold and orange cloth is also 'skin' to a colour range
    dress = region(0.30, 0.52, int(0.09 * (x1 - x0)) + 10, solid & ~skin_like & ~hair_like)
    out["dress"] = median_rgb(dress) if dress.sum() > 400 else None
    return out


# ---------------------------------------------------------------- recolouring a texture
def recolor(img, target_rgb, strength=0.9, bake=None, fade_dark_light=False, dark_scale=None):
    """Move the colours of an image (BGR or BGRA) to a target colour but keep its shading: in Lab, the lightness follows the target a little,
    the colour channels are moved so that the average is the target."""
    has_alpha = img.shape[2] == 4
    bgr = img[:, :, :3].astype(np.float32)
    alpha = img[:, :, 3] if has_alpha else np.full(img.shape[:2], 255, np.uint8)
    if bake is not None:  # the colour factor of the material becomes part of the picture
        bgr = np.clip(bgr * np.array([bake[2], bake[1], bake[0]], np.float32), 0, 255)
    lab = cv2.cvtColor(bgr.astype(np.uint8), cv2.COLOR_BGR2LAB).astype(np.float32)
    live = alpha > 128
    if live.sum() < 10:
        return img
    mean = lab[live].mean(axis=0)
    tl, ta, tb = lab_of(target_rgb)
    if dark_scale is not None:
        tl *= dark_scale
    L, A, B = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    w = np.ones_like(L)
    if fade_dark_light:  # keep pupils and highlights as they are
        w = np.clip(np.minimum((L - 35) / 40.0, (235 - L) / 30.0), 0, 1)
    L2 = L + (tl - mean[0]) * strength * w
    A2 = A + (ta - mean[1]) * w
    B2 = B + (tb - mean[2]) * w
    out = np.dstack([np.clip(L2, 0, 255), np.clip(A2, 0, 255), np.clip(B2, 0, 255)]).astype(np.uint8)
    res = cv2.cvtColor(out, cv2.COLOR_LAB2BGR)
    return np.dstack([res, alpha]) if has_alpha else res


def decode(png):
    return cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED)


def encode(img):
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--template", required=True)
    ap.add_argument("--picture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Character")
    args = ap.parse_args()
    doc, binary = read_glb(open(args.template, "rb").read())
    colors = picture_colors(args.picture)

    views = doc["bufferViews"]
    new_bytes = {}  # image index -> new png bytes
    tex = doc["textures"]
    done = set()

    def image_of(mat):
        t = mat.get("pbrMetallicRoughness", {}).get("baseColorTexture", {}).get("index")
        return tex[t]["source"] if t is not None else None

    def view_bytes(i):
        v = views[doc["images"][i]["bufferView"]]
        return binary[v.get("byteOffset", 0):v.get("byteOffset", 0) + v["byteLength"]]

    brow = None
    if colors["hair"]:
        h = np.array(colors["hair"], np.float32)
        brow = [int(x) for x in h * 0.55]
    applied = {}
    for mat in doc["materials"]:
        name = mat["name"].replace(" (Instance)", "")
        i = image_of(mat)
        if i is None or i in done:
            continue
        role, target, kw = None, None, {}
        if "_HAIR" in name:
            role, target, kw = "hair", colors["hair"], {}
        elif name.endswith("_SKIN"):
            role, target, kw = "skin", colors["skin"], {"strength": 0.8}
        elif "EyeIris" in name:
            role, target, kw = "eye", colors["eye"], {"fade_dark_light": True, "strength": 0.6}
        elif "FaceBrow" in name:
            role, target = "brow", brow
        elif "_CLOTH" in name and "Shoes" not in name and "Tie" not in name:
            role, target = "dress", colors["dress"]
        if role is None or target is None:
            continue
        img = decode(view_bytes(i))
        if img is None:
            continue
        factor = mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [1, 1, 1, 1])
        bake = factor[:3] if any(abs(c - 1) > 0.01 for c in factor[:3]) else None
        new_bytes[i] = encode(recolor(img, target, bake=bake, **kw))
        done.add(i)
        applied[role] = target
        if bake is not None:
            mat["pbrMetallicRoughness"]["baseColorFactor"] = [1, 1, 1, factor[3]]
        mt = mat.get("extensions", {}).get("VRMC_materials_mtoon")
        if mt is not None and "shadeColorFactor" in mt and bake is not None:
            mt["shadeColorFactor"] = [0.8, 0.8, 0.85]

    # the thumbnail of the model: the head of the character
    meta = doc["extensions"]["VRMC_vrm"]["meta"]
    meta["name"] = args.name
    meta["authors"] = ["PromptVRM"]
    pic = cv2.imread(args.picture, cv2.IMREAD_UNCHANGED)
    t = meta.get("thumbnailImage")
    if t is not None and pic is not None:
        ys, xs = np.where(pic[:, :, 3] > 128)
        y0, y1 = ys.min(), ys.max()
        cx = int(np.median(xs[ys < y0 + 0.2 * (y1 - y0)]))
        side = int(0.2 * (y1 - y0))
        crop = pic[max(y0 - side // 8, 0):y0 + side, max(cx - side // 2, 0):cx + side // 2]
        crop = cv2.resize(crop, (256, 256), interpolation=cv2.INTER_AREA)
        bg = np.full(crop.shape[:2] + (3,), 235, np.uint8)
        a = crop[:, :, 3:4] / 255.0
        thumb = (crop[:, :, :3] * a + bg * (1 - a)).astype(np.uint8)
        new_bytes[t] = encode(thumb)

    # rebuild the binary buffer: the changed images take their new bytes, everything else is copied
    replaced = {doc["images"][i]["bufferView"]: b for i, b in new_bytes.items()}
    out, new_views = bytearray(), []
    for k, v in enumerate(views):
        data = replaced.get(k)
        if data is None:
            o = v.get("byteOffset", 0)
            data = binary[o:o + v["byteLength"]]
        out += b"\0" * (-len(out) % 4)
        nv = dict(v)
        nv["byteOffset"] = len(out)
        nv["byteLength"] = len(data)
        new_views.append(nv)
        out += data
    doc["bufferViews"] = new_views
    doc["buffers"][0]["byteLength"] = len(out)
    open(args.out, "wb").write(write_glb(doc, bytes(out)))
    print(json.dumps({"out": args.out, "colors": {k: v for k, v in colors.items()}, "applied": list(applied)}))


main()
