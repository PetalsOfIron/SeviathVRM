# SPDX-License-Identifier: GPL-3.0-or-later
# Makes a custom VRM 0.x character from a picture of it: body and face shape, hair and clothes are built from what the picture shows, on the
# plain VRoid default body (rig, face shapes, hands and spring bones are kept, so tracking and sway work).
#   python generate.py --base fem_vroid.vrm --picture cutout.png --out out.vrm [--name Mia] [--prompt "words"] [--params '{"bust":1.2}']
# Prints {"out": path, "params": {...}} or {"error": "..."}.
import argparse
import json
import sys

import cv2
import numpy as np

import clothgen
import dressgen
import extrasgen
import hairgen
import hairgen2
import vrmkit


def fail(message):
    print(json.dumps({"error": message}))
    sys.exit(1)


# ------------------------------------------------------------------ the picture
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


class Picture:
    """The cut-out character and what can be measured on it. y is counted from the top of the figure in 0..1 of its height."""

    def __init__(self, path, face=None):
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim < 3 or im.shape[2] < 4:
            fail("The picture needs a see-through background (a cut-out character).")
        self.face = face
        self.bgr, self.alpha = im[:, :, :3], im[:, :, 3]
        self.solid = self.alpha > 160
        ys, xs = np.where(self.solid)
        if len(ys) < 1000:
            fail("The picture has no character in it.")
        self.y0, self.y1, self.x0, self.x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        self.H = self.y1 - self.y0
        self.hsv = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2HSV)
        ycc = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2YCrCb)
        self.skin_range = (ycc[:, :, 1] >= 135) & (ycc[:, :, 1] <= 173) & (ycc[:, :, 2] >= 77) & (ycc[:, :, 2] <= 125) & (self.hsv[:, :, 1] > 25) & self.solid
        top = self.solid.copy()
        top[int(self.y0 + 0.2 * self.H):] = False
        tys, txs = np.where(top)
        self.cx = int(np.median(txs)) if len(txs) else (self.x0 + self.x1) // 2
        if self.face:
            self.cx = int(round((self.face["eye_l"][0] + self.face["eye_r"][0]) / 2))
        self.colors = self._colors_from_face() if self.face else self._colors()
        if self.face:
            ey = (self.face["eye_l"][1] + self.face["eye_r"][1]) / 2
            my = self.face["mouth"][1]
            self.eye_row, self.chin_row = int(ey), int(my + 0.8 * (my - ey))
        self.skin = self._skin_like()

    def row(self, f):
        return min(max(int(self.y0 + f * self.H), 0), self.bgr.shape[0] - 1)

    def rgb_median(self, mask):
        px = self.bgr[mask]
        if len(px) < 30:
            return None
        b, g, r = np.median(px, axis=0)
        return [int(r), int(g), int(b)]

    def region(self, a, b, half_w, mask):
        m = np.zeros_like(mask)
        m[self.row(a):self.row(b), max(self.cx - half_w, 0):self.cx + half_w] = True
        return m & mask

    def _colors_from_face(self):
        """Colours read at the places the face finder gave: the eyes, the cheeks and the forehead."""
        f = self.face
        ew = max(float(f["eye_w"]), 8.0)
        ey = (f["eye_l"][1] + f["eye_r"][1]) / 2
        ex = (f["eye_l"][0] + f["eye_r"][0]) / 2
        out = {}
        hsv = self.hsv
        lab = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        def box(cx, cy, hw, hh):
            m = np.zeros(self.solid.shape, bool)
            m[max(int(cy - hh), 0):int(cy + hh), max(int(cx - hw), 0):int(cx + hw)] = True
            return m

        # skin: the cheeks, under the eyes, where it is a plain skin colour (the colour range, not shaded or painted)
        cheeks = (box(f["eye_l"][0], ey + 0.9 * ew, 0.5 * ew, 0.4 * ew) | box(f["eye_r"][0], ey + 0.9 * ew, 0.5 * ew, 0.4 * ew)) & self.solid
        sk = cheeks & self.skin_range
        out["skin"] = self.rgb_median(sk if sk.sum() > 30 else cheeks)
        # eyes: inside a box on every eye, the pixels that are neither skin nor white nor black; the colourful half is the iris
        iris = []
        sc = out["skin"]
        for key in ("eye_l", "eye_r"):
            b = box(f[key][0], f[key][1], 0.55 * ew, 0.5 * ew) & self.solid
            if sc:
                ts = cv2.cvtColor(np.uint8([[sc[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
                not_skin = np.linalg.norm(lab[:, :, 1:] - ts[1:], axis=2) > 22
            else:
                not_skin = np.ones(self.solid.shape, bool)
            cand = b & not_skin & (hsv[:, :, 1] > 60) & (hsv[:, :, 2] > 60) & (hsv[:, :, 2] < 250)
            if cand.sum() > 12:
                sv = hsv[cand][:, 1]
                px = self.bgr[cand]
                iris.append(px[sv >= np.percentile(sv, 45)])
        if iris:
            b_, g_, r_ = np.median(np.concatenate(iris), axis=0)
            out["eye"] = [int(r_), int(g_), int(b_)]
        else:
            out["eye"] = None
        # hair: above the eyes in the middle (the fringe and the top of the head), not skin
        hair_box = box(ex, ey - 1.9 * ew, 1.4 * ew, 0.9 * ew) & self.solid
        if sc:
            ts = cv2.cvtColor(np.uint8([[sc[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
            hair_box &= np.linalg.norm(lab[:, :, 1:] - ts[1:], axis=2) > 12
        out["hair"] = self.rgb_median(hair_box)
        return out

    def _colors(self):
        head_w = max(int(0.09 * self.H), 20)
        out = {}
        out["hair"] = self.rgb_median(self.region(0.0, 0.05, head_w, self.solid))
        out["skin"] = self.rgb_median(self.region(0.09, 0.2, head_w, self.skin_range))
        face = self.region(0.08, 0.2, head_w, self.solid & ~self.skin_range)
        cand = face & (self.hsv[:, :, 1] > 80) & (self.hsv[:, :, 2] > 70)
        if cand.sum() > 25:
            px = self.bgr[cand]
            sv = self.hsv[cand][:, 1]
            keep = px[sv >= np.percentile(sv, 50)]
            b, g, r = np.median(keep, axis=0)
            out["eye"] = [int(r), int(g), int(b)]
        else:
            out["eye"] = None
        return out

    def _skin_like(self):
        """Skin by colour: close to the face colour in the green-red (a) and blue-yellow (b) directions, and not too bright or dark. Gold and orange
        cloth is more yellow than skin, so it is told apart even when it is shaded like skin."""
        sc = self.colors.get("skin")
        if not sc:
            return self.skin_range
        lab = cv2.cvtColor(self.bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        ts = cv2.cvtColor(np.uint8([[sc[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
        L, A, B = lab[:, :, 0] - 128 + 128, lab[:, :, 1] - 128, lab[:, :, 2] - 128
        ta, tb = ts[1] - 128, ts[2] - 128
        hue = np.degrees(np.arctan2(B, A))
        hue_s = np.degrees(np.arctan2(tb, ta))
        chroma = np.hypot(A, B)
        chroma_s = max(float(np.hypot(ta, tb)), 6.0)
        # skin has the hue of the face skin in light and in shade (shade makes it darker and a little more orange), gold and brown cloth is more yellow
        return (np.abs(hue - hue_s) < 11) & (chroma > 0.35 * chroma_s) & (chroma < 2.1 * chroma_s) & (lab[:, :, 0] > ts[0] - 80) & (lab[:, :, 0] < ts[0] + 30) & self.solid

    def hair_like(self):
        h = self.colors.get("hair")
        if not h:
            return np.zeros_like(self.solid)
        hr = np.array([h[2], h[1], h[0]], np.float32)
        return (np.linalg.norm(self.bgr.astype(np.float32) - hr, axis=2) < 48) & self.solid

    def width_at(self, f, mask=None):
        """Width of the figure at a height (fraction from the top) and where it starts and ends, using the middle run of pixels."""
        m = self.solid if mask is None else mask
        r = m[self.row(f)]
        xs = np.where(r)[0]
        if len(xs) == 0:
            return 0, 0, 0
        # the run that contains the middle line
        runs, start = [], xs[0]
        for a, b in zip(xs[:-1], xs[1:]):
            if b - a > 3:
                runs.append((start, a))
                start = b
        runs.append((start, xs[-1]))
        mid = [r_ for r_ in runs if r_[0] <= self.cx <= r_[1]]
        s, e = mid[0] if mid else max(runs, key=lambda q: q[1] - q[0])
        return (e - s + 1) / self.H, s, e


BODY_TYPES = {
    # about 9 heads tall: a small head with a pointed chin, a slim long neck, narrow shoulders, a very small waist, a high round bust, slim arms, long slim legs
    "anime_girl": {"height": 1.00, "head": 0.86, "legs": 1.10, "neck": 1.15, "torso": 0.98, "shoulders": 0.92, "waist": 0.74, "hips": 1.12, "thighs": 1.02, "arms": 0.90, "arm_len": 1.05, "bust": 1.90, "jaw": 0.90, "chin": 1.16, "face_w": 0.96},
    # a little taller and sturdier: armoured, the same small head and long legs, a slightly lower bust
    "dragon_girl": {"height": 1.06, "head": 0.88, "legs": 1.12, "neck": 1.10, "torso": 1.00, "shoulders": 0.97, "waist": 0.78, "hips": 1.08, "thighs": 0.98, "arms": 0.96, "arm_len": 1.06, "bust": 1.55, "jaw": 0.94, "chin": 1.12, "face_w": 0.97},
    # tall and slender, the longest neck and legs, the narrowest shoulders, a small round bust
    "elf": {"height": 1.08, "head": 0.85, "legs": 1.16, "neck": 1.32, "torso": 0.97, "shoulders": 0.88, "waist": 0.72, "hips": 1.03, "thighs": 0.93, "arms": 0.88, "arm_len": 1.08, "bust": 1.40, "jaw": 0.90, "chin": 1.20, "face_w": 0.93},
}


def body_variation(prompt, seed):
    """A body that is different for every prompt and seed (the same words and seed give the same body), clearly away from the plain VRoid body,
    and the words of the prompt (slim, curvy, athletic, petite, tall, chibi...) decide on top of that."""
    import hashlib
    h = int(hashlib.sha256(f"{prompt}|{seed}".encode()).hexdigest()[:8], 16)
    r = np.random.default_rng(h)
    t0 = (prompt or "").lower()
    if any(w in t0 for w in ("dragon", "armor", "armour", "knight", "warrior", "demon")):
        kind = "dragon_girl"
    elif any(w in t0 for w in ("elf", "elven", "fairy", "fae", "queen", "princess", "noble")):
        kind = "elf"
    else:
        kind = ["anime_girl", "dragon_girl", "elf", "anime_girl"][int(r.integers(0, 4))]
    v = dict(BODY_TYPES[kind])
    # every prompt is a different person of that type: a few percent either way, a bit more in the bust, hips and height
    for k, spread in (("height", 0.05), ("head", 0.03), ("legs", 0.04), ("neck", 0.10), ("torso", 0.03), ("shoulders", 0.04), ("waist", 0.05), ("hips", 0.08), ("thighs", 0.08),
                      ("arms", 0.06), ("arm_len", 0.03), ("bust", 0.25), ("jaw", 0.04), ("chin", 0.05), ("face_w", 0.03)):
        v[k] = float(v[k] * (1.0 + r.uniform(-spread, spread)))
    v["kind"] = kind
    t = (prompt or "").lower()
    def has(*w):
        return any(x in t for x in w)
    if has("tall", "statuesque", "amazon"):
        v.update(height=1.12, legs=1.14, neck=1.2)
    if has("petite", "short girl", "small girl", "tiny"):
        v.update(height=0.9, legs=0.95, bust=min(v["bust"], 1.0))
    if has("chibi", "cute small", "kawaii small"):
        v.update(height=0.82, head=1.4, legs=0.78, neck=0.7, arm_len=0.85, bust=0.8, hips=1.0, thighs=1.0)
    if has("slim", "slender", "thin", "lithe", "delicate"):
        v.update(waist=0.80, hips=1.0, thighs=1.0, arms=0.9, bust=min(v["bust"], 1.2), shoulders=0.93)
    if has("curvy", "voluptuous", "thicc", "hourglass", "busty", "large breasts", "big breasts"):
        v.update(bust=2.1, hips=1.36, thighs=1.34, waist=0.78)
    if has("flat chest", "small breasts", "flat-chested"):
        v.update(bust=0.7)
    if has("athletic", "muscular", "strong", "warrior", "fit", "toned"):
        v.update(shoulders=1.14, arms=1.28, thighs=1.22, waist=0.98, bust=min(v["bust"], 1.05), arm_len=1.04)
    if has("elf", "elven"):
        v.update(neck=max(v["neck"], 1.15), face_w=0.95, jaw=0.95, chin=1.1)
    return v


def measure(pic, params_in, prompt="", seed=1):
    """Body numbers from the picture (everything is relative to the plain base body; 1.0 means the same as the base)."""
    p = {"height": 1.0, "head": 1.0, "legs": 1.0, "torso": 1.0, "shoulders": 1.0, "bust": 1.0, "waist": 1.0, "hips": 1.0, "thighs": 1.0, "arms": 1.0, "jaw": 1.0, "chin": 1.0, "eye_size": 1.0, "eye_gap": 1.0, "face_w": 1.0, "neck": 1.0, "arm_len": 1.0}
    # the arm span against the height (T-pose): wide arms mean wide shoulders
    span = (pic.x1 - pic.x0) / pic.H
    p["shoulders"] = float(np.clip(1.0 + (span - 0.95) * 0.5, 0.85, 1.2))
    if getattr(pic, "chin_row", None) is not None:
        head_h = (pic.chin_row - pic.eye_row) / 0.42
        body = (pic.y1 - pic.chin_row) + head_h * 0.58
        p["head"] = float(np.clip(7.6 / (body / max(head_h, 1)), 0.97, 1.03))
    # where the chin is: the bottom of the skin below the eyes in the middle of the head
    face = pic.region(0.05, 0.3, max(int(0.08 * pic.H), 16), pic.skin)
    rows = np.where(face.any(axis=1))[0]
    if len(rows) > 10:
        chin = (rows.max() - pic.y0) / pic.H
        head_h = chin  # the head runs from the top of the figure to the chin
        # 7 to 8 heads tall is usual; a bigger head makes a cuter, smaller-bodied character
        heads = 1.0 / max(head_h, 0.05)
        p["head"] = float(np.clip(7.6 / heads, 0.97, 1.03))
    # waist and hips against the base proportions (clipped: a skirt or hair can fool the silhouette)
    if pic.colors.get("skin") is not None:
        w_waist = pic.width_at(0.42, pic.solid & ~pic.hair_like())[0]
        w_hips = pic.width_at(0.52, pic.solid & ~pic.hair_like())[0]
        if w_waist > 0 and w_hips > 0:
            p["waist"] = float(np.clip(w_waist / 0.145, 0.8, 1.25))
            p["hips"] = float(np.clip(w_hips / 0.185, 0.85, 1.3))
    # what the picture shows (kept where it is more than a hint) and the variation of this prompt (strongest where the picture says nothing)
    var = body_variation(prompt, seed)
    p["kind"] = var.pop("kind", "anime_girl")
    for k, vv in var.items():
        picture_says = abs(p.get(k, 1.0) - 1.0) > 0.06
        p[k] = float(p.get(k, 1.0) * (vv if not picture_says else 1.0 + (vv - 1.0) * 0.5))
    lim = {"height": (0.82, 1.14), "legs": (0.78, 1.20), "waist": (0.68, 0.94), "hips": (0.95, 1.42), "thighs": (0.88, 1.40), "bust": (0.7, 2.3), "head": (0.80, 1.45), "neck": (0.65, 1.4)}
    for k, (lo, hi) in lim.items():
        p[k] = float(np.clip(p.get(k, 1.0), lo, hi))
    for k, v in params_in.items():
        if k in p:
            p[k] = float(v)
    return p


# ------------------------------------------------------------------ the body and the face
class Base:
    def __init__(self, path):
        self.g = vrmkit.Glb(open(path, "rb").read())
        d = self.g.doc
        self.human = {h["bone"]: h["node"] for h in d["extensions"]["VRM"]["humanoid"]["humanBones"]}
        self.world = self.g.world_positions()
        self.prims = []  # (mesh, primitive) of every skinned primitive
        for m in d["meshes"]:
            for pr in m["primitives"]:
                self.prims.append(pr)

    def pos(self, bone):
        return self.world[self.human[bone]]


def seg_dist(P, a, b):
    ab = b - a
    t = np.clip(((P - a) @ ab) / max(ab @ ab, 1e-9), 0, 1)
    q = a + t[:, None] * ab
    return np.linalg.norm(P - q, axis=1), t, q


def shape_field(base, prm):
    """Returns f(points) -> new points, the same for the body, the face and the joints so they stay together."""
    J = base.pos
    hips, neck, head = J("hips"), J("neck"), J("head")
    top = max(prm_top(base), head[1] + 0.2)
    knee_y = (J("leftLowerLeg")[1] + J("rightLowerLeg")[1]) / 2
    sh_x = abs(J("leftShoulder")[0])
    waist_y = hips[1] + 0.045
    chest_y = J("chest")[1]
    S = prm["height"]
    legs, torso, headk = prm["legs"], prm["torso"], prm["head"]
    # vertical map: legs, torso, head each scale on their own
    nk = prm.get("neck", 1.0)
    ky = np.array([0.0, hips[1], neck[1], head[1], top])
    y_neck_new = hips[1] * legs + (neck[1] - hips[1]) * torso
    y_head_new = y_neck_new + (head[1] - neck[1]) * nk
    vy = np.array([0.0, hips[1] * legs, y_neck_new, y_head_new, y_head_new + (top - head[1])])
    bust_c = [np.array([sx * 0.0538, chest_y + 0.107 - 0.0073, J("chest")[2] + 0.0146 - 0.069]) for sx in (-1, 1)]
    legsegs = [(J("leftUpperLeg"), J("leftLowerLeg")), (J("rightUpperLeg"), J("rightLowerLeg"))]
    armsegs = [(J("leftUpperArm"), J("leftLowerArm")), (J("leftLowerArm"), J("leftHand")), (J("rightUpperArm"), J("rightLowerArm")), (J("rightLowerArm"), J("rightHand"))]
    head_c = np.array([0.0, head[1] + 0.06, head[2]])

    def f(P):
        P = np.array(P, np.float64).copy()
        x, y, z = P[:, 0].copy(), P[:, 1].copy(), P[:, 2].copy()
        # arms and legs thicker or thinner: around their own axis (before anything else moves)
        out = P.copy()
        for a, b in legsegs:
            d, t, q = seg_dist(P, a, b)
            near = (d < 0.16) & (P[:, 1] < hips[1] + 0.02) & (P[:, 1] > knee_y - 0.15)
            k = 1 + (prm["thighs"] - 1) * smooth(0.0, 0.2, t) * (1 - smooth(0.45, 1.05, t)) * near
            out += (P - q) * (k - 1)[:, None] * (P[:, 1:2] * 0 + 1)
        for a, b in armsegs:
            d, t, q = seg_dist(P, a, b)
            near = d < 0.07
            out += (P - q) * ((prm["arms"] - 1) * near)[:, None]
        x, y, z = out[:, 0], out[:, 1], out[:, 2]
        # waist and hips: scale the width and depth around the middle line in a band
        cx, cz = hips[0], hips[2]
        wk = 1 + (prm["waist"] - 1) * np.exp(-((y - waist_y) / 0.07) ** 2) * (np.abs(x) < sh_x * 0.95)
        hk = 1 + (prm["hips"] - 1) * np.exp(-(((y - (hips[1] - 0.03)) / 0.09) ** 2)) * (np.abs(x) < 0.3)
        k = wk * hk
        x = cx + (x - cx) * k
        z = cz + (z - cz) * (1 + (k - 1) * 0.8)
        # shoulders: the torso gets wider and the arms move out as a whole, not stretched
        sh = prm["shoulders"]
        band = smooth(chest_y - 0.02, chest_y + 0.08, y) * (1 - smooth(neck[1] + 0.02, neck[1] + 0.12, y))
        ax = np.abs(x)
        wide = np.where(ax < sh_x, ax * (1 + (sh - 1) * band), sh_x * (1 + (sh - 1) * band) + (ax - sh_x) * prm.get("arm_len", 1.0))
        x = np.sign(x) * wide
        # the bust: pushed out to the front (VRM 0.x faces -z)
        for c in bust_c:
            r2 = ((x - c[0]) ** 2 + (y - c[1]) ** 2 + (z - c[2]) ** 2)
            g = np.exp(-r2 / (2 * 0.062 ** 2)) * (z < c[2] + 0.04)
            z = z - (prm["bust"] - 1) * 0.062 * g
            y = y + (prm["bust"] - 1) * 0.010 * g
        # the head: bigger or smaller, jaw and chin, around its middle
        hb = smooth(neck[1] + 0.01, head[1] + 0.03, y)
        pv = np.array([hips[0], neck[1], neck[2]])
        hs = 1 + (headk - 1) * hb
        x = pv[0] + (x - pv[0]) * hs
        z = pv[2] + (z - pv[2]) * hs
        y = pv[1] + (y - pv[1]) * hs
        hx = x
        lower = (1 - smooth(head[1] + 0.03, head[1] + 0.13, y)) * hb
        x = np.where(hb > 0, hx * (1 + (prm["face_w"] - 1) * hb * 0.6 + (prm["jaw"] - 1) * lower * 0.8), x)
        y = y - np.where(hb > 0, (prm["chin"] - 1) * 0.02 * lower * (1 - smooth(head[1] + 0.08, head[1] + 0.13, y)), 0)
        # the vertical map (legs, torso and head lengths) and the overall height
        y = np.interp(y, ky, vy, right=None)
        above = P[:, 1] > ky[-1]
        y = np.where(above, vy[-1] + (out[:, 1] - ky[-1]), y)
        res = np.stack([x, y, z], axis=1) * S
        return res

    return f


def prm_top(base):
    top = 0.0
    for pr in base.prims:
        pos = base.g.read(pr["attributes"]["POSITION"])
        top = max(top, float(pos[:, 1].max()))
    return top


def apply_shape(base, prm):
    g, d = base.g, base.g.doc
    f = shape_field(base, prm)
    scale_xyz = prm["height"]
    # every point of every mesh (and the face shapes, which are offsets: scaled by the size of the head and the height)
    done_pos, done_tgt = set(), set()
    for pr in base.prims:
        a = pr["attributes"]["POSITION"]
        if a not in done_pos:  # parts of one mesh often share their points
            done_pos.add(a)
            g.write_back(a, f(g.read(a)))
        for t in pr.get("targets", []):
            if "POSITION" in t and t["POSITION"] not in done_tgt:
                done_tgt.add(t["POSITION"])
                g.write_back(t["POSITION"], g.read(t["POSITION"]).astype(np.float64) * prm["head"] * scale_xyz)
    # the joints: the same map, so the skeleton fits the body; the inverse bind matrices follow
    W = base.world
    W2 = f(W)
    # nodes that are not joints (meshes) stay at the origin
    for i, n in enumerate(d["nodes"]):
        if "mesh" in n:
            W2[i] = W[i]
    g.set_world_positions(W2)
    for sk in d["skins"]:
        ibm = np.zeros((len(sk["joints"]), 16), np.float32)
        for k, j in enumerate(sk["joints"]):
            m = np.eye(4)
            m[:3, 3] = -W2[j]
            ibm[k] = m.T.reshape(16)
        g.write_back(sk["inverseBindMatrices"], ibm)
    base.world = g.world_positions()


def lab_target(rgb):
    return cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)


def recolor_image(img, target_rgb, strength=0.9, ignore_dark=True, fade=False):
    has_alpha = img.ndim == 3 and img.shape[2] == 4
    bgr = img[:, :, :3]
    alpha = img[:, :, 3] if has_alpha else np.full(img.shape[:2], 255, np.uint8)
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    live = alpha > 128
    sel = live & (lab[:, :, 0] > 90) if ignore_dark else live
    if sel.sum() < 20:
        sel = live
    mean = lab[sel].mean(axis=0)
    t = lab_target(target_rgb)
    L = lab[:, :, 0]
    w = np.ones_like(L)
    if fade:  # keep the pupil and the highlights
        w = np.clip(np.minimum((L - 35) / 40.0, (235 - L) / 30.0), 0, 1)
    lab[:, :, 0] = L + (t[0] - mean[0]) * strength * w
    lab[:, :, 1] += (t[1] - mean[1]) * w
    lab[:, :, 2] += (t[2] - mean[2]) * w
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    return np.dstack([out, alpha]) if has_alpha else out


def recolor_face_and_skin(base, pic):
    """Skin, eyes and brows take the colours of the picture."""
    g, d = base.g, base.g.doc
    props = d["extensions"]["VRM"]["materialProperties"]
    jobs = []
    hair = pic.colors.get("hair")
    for mp in props:
        name = mp.get("name", "")
        tex = mp.get("textureProperties", {}).get("_MainTex")
        if tex is None:
            continue
        if name.endswith("_SKIN (Instance)") and pic.colors.get("skin"):
            jobs.append((tex, pic.colors["skin"], 0.85, True, False))
        elif "FaceBrow" in name and hair:
            jobs.append((tex, [int(c * 0.55) for c in hair], 0.9, False, False))
    done = set()
    for tex, color, k, dark, fade in jobs:
        src = d["textures"][tex]["source"]
        if src in done:
            continue
        done.add(src)
        img = cv2.imdecode(np.frombuffer(g.image_bytes(src), np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            continue
        ok, buf = cv2.imencode(".png", recolor_image(img, color, k, dark, fade))
        g.replace_image(src, buf.tobytes())


def two_eyes(img_bgra_or_bgr):
    """The two irises of a generated eye sheet (two eyes side by side on a plain background): (bgr, mask) for the left one and the right one."""
    bgr = img_bgra_or_bgr[:, :, :3]
    if img_bgra_or_bgr.shape[2] == 4 and img_bgra_or_bgr[:, :, 3].min() < 200:
        fg = img_bgra_or_bgr[:, :, 3] > 128
    else:
        # the plain background is the colour of the corners
        corners = np.concatenate([bgr[:6, :6].reshape(-1, 3), bgr[:6, -6:].reshape(-1, 3), bgr[-6:, :6].reshape(-1, 3), bgr[-6:, -6:].reshape(-1, 3)])
        bg = np.median(corners, axis=0)
        fg = np.linalg.norm(bgr.astype(np.float32) - bg.astype(np.float32), axis=2) > 38
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    comps = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]
    if len(comps) < 2:
        return None
    comps.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    out = []
    for i in comps:
        x, y, w, h = stats[i, :4]
        m = (labels[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        out.append((bgr[y:y + h, x:x + w].copy(), m))
    return out


def draw_iris(w, h, rgb, seed=0):
    """An anime iris on an ellipse of w x h pixels: a dark ring at the edge, radial streaks, a bright ring round the pupil, the pupil, a lighter
    reflection at the bottom and a shadow under the upper lid. Returns BGRA."""
    rng = np.random.default_rng(seed)
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
    u = (xs - w / 2 + 0.5) / (w / 2)
    v = (ys - h / 2 + 0.5) / (h / 2)
    r = np.sqrt(u * u + v * v)
    th = np.arctan2(v, u)
    c = np.array(rgb[::-1], np.float32)
    hsv = cv2.cvtColor(np.uint8([[c]]), cv2.COLOR_BGR2HSV)[0, 0].astype(np.float32)
    dark = np.array(cv2.cvtColor(np.uint8([[[hsv[0], min(hsv[1] * 1.1 + 30, 255), hsv[2] * 0.38]]]), cv2.COLOR_HSV2BGR)[0, 0], np.float32)
    light = np.array(cv2.cvtColor(np.uint8([[[hsv[0], hsv[1] * 0.55, min(hsv[2] * 1.35 + 30, 255)]]]), cv2.COLOR_HSV2BGR)[0, 0], np.float32)
    # radial colour: dark at the rim, the colour in the middle, light near the pupil
    t = np.clip((r - 0.28) / 0.62, 0, 1)
    col = light[None, None, :] * (1 - t[:, :, None]) + c[None, None, :] * np.clip(t * 1.8, 0, 1)[:, :, None]
    col = col * (1 - np.clip((t - 0.55) / 0.45, 0, 1)[:, :, None]) + dark[None, None, :] * np.clip((t - 0.55) / 0.45, 0, 1)[:, :, None]
    # streaks that run out from the pupil
    ph = rng.random(6) * 6.28
    streak = 0.5 * np.sin(th * 21 + ph[0]) + 0.3 * np.sin(th * 37 + ph[1]) + 0.2 * np.sin(th * 53 + ph[2])
    col *= (1 + 0.16 * streak * np.clip(1.2 - r, 0, 1) * np.clip(r * 3, 0, 1))[:, :, None]
    # the limbal ring
    ring = np.clip((r - 0.86) / 0.14, 0, 1)
    col *= (1 - 0.55 * ring)[:, :, None]
    # the shadow of the upper lid: darker at the top
    col *= (1 - 0.45 * np.clip((-v - 0.1) / 0.9, 0, 1) ** 1.4)[:, :, None]
    # a lighter crescent at the bottom (the light that goes through the eye)
    low = np.clip((v - 0.15) / 0.85, 0, 1) * np.clip(1 - np.abs(u) * 1.1, 0, 1) * np.clip(1 - r * 0.2, 0, 1)
    col = col * (1 - 0.5 * low[:, :, None]) + light[None, None, :] * (0.5 * low[:, :, None])
    # the pupil: an ellipse, black, with a soft edge
    pup = np.clip(1 - (np.sqrt((u / 0.3) ** 2 + (v / 0.42) ** 2) - 1) / 0.12, 0, 1)
    col = col * (1 - pup[:, :, None]) + np.array([12, 8, 8], np.float32) * pup[:, :, None]
    alpha = np.clip((1 - r) * (min(w, h) / 2) / 1.5, 0, 1)
    return np.dstack([np.clip(col, 0, 255).astype(np.uint8), (alpha * 255).astype(np.uint8)])


def apply_procedural_irises(base, eye_rgb):
    g, d = base.g, base.g.doc
    props = d["extensions"]["VRM"]["materialProperties"]
    mp = next((m for m in props if "EyeIris" in m.get("name", "")), None)
    if mp is None or eye_rgb is None:
        return False
    src = d["textures"][mp["textureProperties"]["_MainTex"]]["source"]
    tex = cv2.imdecode(np.frombuffer(g.image_bytes(src), np.uint8), cv2.IMREAD_UNCHANGED)
    if tex is None or tex.shape[2] < 4:
        return False
    fg = (tex[:, :, 3] > 40).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    comps = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]
    k = 3  # drawn three times as big, so the eye stays sharp in close-ups (the picture is addressed by 0..1, so the size does not matter)
    out = np.zeros((tex.shape[0] * k, tex.shape[1] * k, 4), np.uint8)
    for j, i in enumerate(comps):
        x, y, w, h = stats[i, :4]
        out[y * k:(y + h) * k, x * k:(x + w) * k] = draw_iris(w * k, h * k, eye_rgb, seed=j)
    ok, buf = cv2.imencode(".png", out)
    g.replace_image(src, buf.tobytes())
    return True


def apply_eyes(base, eyes_path):
    """The irises of the base eye texture are replaced by the two irises of a generated sheet."""
    g, d = base.g, base.g.doc
    props = d["extensions"]["VRM"]["materialProperties"]
    mp = next((m for m in props if "EyeIris" in m.get("name", "")), None)
    if mp is None:
        return False
    src = d["textures"][mp["textureProperties"]["_MainTex"]]["source"]
    tex = cv2.imdecode(np.frombuffer(g.image_bytes(src), np.uint8), cv2.IMREAD_UNCHANGED)
    sheet = cv2.imread(eyes_path, cv2.IMREAD_UNCHANGED)
    if tex is None or sheet is None:
        return False
    if sheet.ndim == 2:
        sheet = cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR)
    new = two_eyes(sheet)
    if new is None:
        return False
    if tex.shape[2] == 3:
        tex = np.dstack([tex, np.full(tex.shape[:2], 255, np.uint8)])
    slots = two_eyes(np.dstack([tex[:, :, :3], np.where(tex[:, :, 3] > 40, 255, 0).astype(np.uint8)]))
    if slots is None:
        return False
    # where the base irises are: their bounding boxes
    fg = (tex[:, :, 3] > 40).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    comps = sorted(range(1, n), key=lambda i: -stats[i, cv2.CC_STAT_AREA])[:2]
    comps.sort(key=lambda i: stats[i, cv2.CC_STAT_LEFT])
    out = tex.copy()
    out[:, :, 3] = 0
    out[:, :, :3] = 0
    for i, (img, m) in zip(comps, new):
        x, y, w, h = stats[i, :4]
        img2 = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        m2 = cv2.resize(m, (w, h), interpolation=cv2.INTER_AREA)
        m2 = cv2.GaussianBlur(m2, (3, 3), 0)
        out[y:y + h, x:x + w, :3] = img2
        out[y:y + h, x:x + w, 3] = m2
    ok, buf = cv2.imencode(".png", out)
    g.replace_image(src, buf.tobytes())
    return True


def cover_underwear(base, pic):
    """The plain VRoid body has black underwear painted into its texture: it takes the colour of the dress (or the skin colour for a bare body)."""
    import clothgen
    g, d = base.g, base.g.doc
    valid = clothgen.cloth_mask(pic)
    hw = max(int(0.1 * pic.H), 20)
    m = pic.region(0.3, 0.5, hw, valid)
    col = pic.rgb_median(m) or pic.colors.get("skin") or [200, 170, 160]
    for mp in d["extensions"]["VRM"]["materialProperties"]:
        if "Body_00_SKIN" not in mp.get("name", ""):
            continue
        src = d["textures"][mp["textureProperties"]["_MainTex"]]["source"]
        img = cv2.imdecode(np.frombuffer(g.image_bytes(src), np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return
        lab = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2LAB)
        dark = lab[:, :, 0] < 70
        dark = cv2.dilate(dark.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        img[dark, :3] = np.array(col[::-1], np.uint8)
        ok, buf = cv2.imencode(".png", img)
        g.replace_image(src, buf.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--picture", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="Character")
    ap.add_argument("--prompt", default="")
    ap.add_argument("--params", default="{}")
    ap.add_argument("--eyes", default="")
    ap.add_argument("--dress", default="")
    ap.add_argument("--face", default="")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    pic = Picture(args.picture, json.loads(args.face) if args.face else None)
    prm = measure(pic, json.loads(args.params), args.prompt, args.seed)
    base = Base(args.base)
    apply_shape(base, prm)
    opts = {"seed": args.seed, "prompt": args.prompt}
    recolor_face_and_skin(base, pic)
    cover_underwear(base, pic)
    if args.eyes:
        apply_eyes(base, args.eyes)
    else:
        apply_procedural_irises(base, pic.colors.get("eye"))
    hairgen2.add_hair(base, pic, prm, opts)
    if args.dress:
        dressgen.add_dress(base, args.dress, opts)
    else:
        clothgen.add_clothes(base, pic, prm, opts)
    extras = extrasgen.add_extras(base, pic, opts)
    open(args.out, "wb").write(base.g.compact_and_pack())
    print(json.dumps({"out": args.out, "params": prm, "colors": pic.colors, "extras": extras}))


if __name__ == "__main__":
    main()
