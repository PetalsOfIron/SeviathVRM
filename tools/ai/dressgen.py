# SPDX-License-Identifier: GPL-3.0-or-later
# A flat design of a dress (a front view with a see-through background, from the picture AI) becomes the garment: the bodice is a thin shell over
# the torso, the skirt a cone on chains of bones that sway, both cut to the outline of the design by its transparency.
import cv2
import numpy as np

import clothgen
import hairgen


def filled_texture_from(bgr, valid):
    """The colours under the see-through parts: the nearest opaque colour, so the edges have no dark fringe."""
    inv = (~valid).astype(np.uint8)
    dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(valid)
    if len(ys) == 0:
        return bgr.copy()
    table = np.zeros((labels.max() + 1, 3), np.uint8)
    table[labels[ys, xs]] = bgr[ys, xs]
    out = table[labels]
    out[valid] = bgr[valid]
    return out


class DressArt:
    def __init__(self, path):
        im = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        if im is None or im.ndim < 3 or im.shape[2] < 4:
            raise ValueError("the dress picture needs a see-through background")
        self.bgr, self.alpha = im[:, :, :3], im[:, :, 3]
        self.mask = self.alpha > 128
        ys, xs = np.where(self.mask)
        self.y0, self.y1, self.x0, self.x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        self.cx = float(np.median(xs))
        H = self.y1 - self.y0
        n = self.mask.shape[0]
        w = np.zeros(n, np.float32)
        half = np.zeros(n, np.float32)
        c = int(self.cx)
        for y in range(self.y0, self.y1 + 1):
            r = self.mask[y]
            if not r[c]:
                continue
            s = e = c
            while s > 0 and r[s - 1]:
                s -= 1
            while e < len(r) - 1 and r[e + 1]:
                e += 1
            w[y] = e - s + 1
            half[y] = max(self.cx - s, e - self.cx) + 0.5
        self.width = cv2.GaussianBlur(w.reshape(-1, 1), (1, 1), 0).reshape(-1)
        k = np.ones(7, np.float32) / 7
        self.width = np.convolve(w, k, mode="same")
        self.half = np.convolve(half, k, mode="same")
        peak = self.width.max()
        rows = np.where(self.width > 0.12 * peak)[0]
        self.hem = int(rows.max()) if len(rows) else self.y1
        # the neckline: the first row where the middle of the dress is solid and wide enough to be a bodice
        self.neck = self.y0
        for y in range(self.y0, self.hem):
            if self.width[y] > 0.07 * peak and self.width[y] > 30:
                self.neck = y
                break
        # the waist: the narrowest row in a window below the neckline (the bodice is a fifth to two fifths of the dress)
        span = max(self.hem - self.neck, 10)
        lo, hi = int(self.neck + 0.12 * span), int(self.neck + 0.40 * span)
        seg = self.width[lo:hi].copy()
        seg[seg < 8] = 1e9
        self.waist = int(lo + np.argmin(seg))
        self.rgb = filled_texture_from(self.bgr, self.mask)


def add_dress(base, art_path, opts):
    g, d = base.g, base.g.doc
    art = DressArt(art_path)
    surf = hairgen.Surfaces(base)
    J = base.pos
    hips_y = float(J("hips")[1])
    waist_y = hips_y + 0.045
    chest_top = float(surf.neck_y) - 0.03
    hip_half = surf.torso_at(hips_y)[0]
    waist_half = surf.torso_at(waist_y)[0]
    Hpx, Wpx = art.bgr.shape[:2]
    s_low = waist_half / max(art.half[art.waist], 1.0)  # metres per pixel: width, and the part below the waist
    s_up = (chest_top - waist_y) / max(art.waist - art.neck, 1)  # metres per pixel above the waist
    hem_y = max(waist_y - (art.hem - art.waist) * s_low, 0.03)
    hem_y = min(hem_y, hips_y - 0.12)

    def row_of(y):
        if y >= waist_y:
            return art.waist - (y - waist_y) / s_up
        return art.waist + (waist_y - y) * (art.hem - art.waist) / max(waist_y - hem_y, 1e-3)

    def uv_of(x, y):
        r = row_of(y)
        col = art.cx - x / s_low  # the left of the picture is the character's right (+x)
        return col / Wpx, r / Hpx

    body_mesh = d["meshes"][1]
    skin_prim = next(p for p in body_mesh["primitives"] if d["materials"][p["material"]]["name"].startswith("N00_000_00_Body"))
    acc = skin_prim["attributes"]
    P = g.read(acc["POSITION"]).astype(np.float64)
    N = g.read(acc["NORMAL"]).astype(np.float64)
    JO = g.read(acc["JOINTS_0"]).astype(np.int64)
    WE = g.read(acc["WEIGHTS_0"]).astype(np.float64)
    T = g.read(skin_prim["indices"]).reshape(-1, 3).astype(np.int64)
    sh_x = abs(J("leftShoulder")[0])
    keep = (P[:, 1] < chest_top + 0.045) & (P[:, 1] > hips_y - 0.035) & (np.abs(P[:, 0]) < sh_x * 1.1)
    Tg = T[keep[T].all(axis=1)]
    new_nodes = []
    shell = None
    if len(Tg) > 20:
        used = np.unique(Tg)
        remap = -np.ones(len(P), np.int64)
        remap[used] = np.arange(len(used))
        uv = np.array([uv_of(P[i, 0], P[i, 1]) for i in used], np.float32)
        shell = (P[used] + N[used] * 0.006, N[used], uv, JO[used], WE[used], remap[Tg])
    n_rings = 9
    ring_y = np.linspace(hips_y + 0.01, hem_y, n_rings)
    ring_hw = []
    for y in ring_y:
        ri = int(np.clip(row_of(y), 0, Hpx - 1))
        hp = art.half[ri] if art.half[ri] > 1 else art.half[art.waist]
        ring_hw.append(float(np.clip(hp * s_low, hip_half * 1.06, 0.5)))
    ring_hw = np.array(ring_hw)
    ring_hw[0] = hip_half * 1.04
    skirt = {"y": ring_y, "hw": ring_hw, "chains": []}

    class Dummy:
        def to_px(self, P_):
            return np.zeros(len(P_)), np.zeros(len(P_))

    class DummyPic:
        class bgr:
            shape = (1, 1)

    sv, sn, _, sj, sw, st = clothgen.build_skirt(base, Dummy(), skirt, DummyPic(), new_nodes, 0)
    nR, nA = n_rings, 28
    suv = []
    for r in range(nR):
        ri = float(np.clip(row_of(ring_y[r]), 0, Hpx - 1))
        half_px = art.half[int(ri)] if art.half[int(ri)] > 1 else art.half[art.waist]
        for k in range(nA):
            a = k / nA * 2 * np.pi
            suv.append([(art.cx - np.cos(a) * half_px) / Wpx, ri / Hpx])
    suv = np.array(suv, np.float32)
    for k in range(nA):  # a wavy hem
        sv[(nR - 1) * nA + k, 1] += 0.012 * np.sin(k / nA * 2 * np.pi * 9)
    body_skin = d["skins"][1]
    joint_nodes = list(body_skin["joints"]) + [n for n, _ in new_nodes]
    index_of = {n: k for k, n in enumerate(joint_nodes)}
    sj = np.vectorize(lambda n: index_of.get(int(n), 0))(sj).astype(np.uint16)
    if shell is not None:
        V1, N1, UV1, J1, W1, T1 = shell
        V = np.concatenate([V1, sv])
        NN = np.concatenate([N1, sn])
        UV = np.concatenate([UV1, suv])
        JJ = np.concatenate([J1.astype(np.uint16), sj])
        WW = np.concatenate([W1, sw])
        TT = np.concatenate([T1.reshape(-1, 3), st + len(V1)])
    else:
        V, NN, UV, JJ, WW, TT = sv, sn, suv, sj, sw, st
    W2 = g.world_positions()
    ibm = np.zeros((len(joint_nodes), 16), np.float32)
    for k, j in enumerate(joint_nodes):
        m = np.eye(4)
        m[:3, 3] = -W2[j]
        ibm[k] = m.T.reshape(16)
    skin_i = len(d["skins"])
    d["skins"].append({"joints": joint_nodes, "inverseBindMatrices": g.add_accessor(ibm, "MAT4")})
    ok, buf = cv2.imencode(".png", np.dstack([art.rgb, art.alpha]))
    tex = g.add_texture(buf.tobytes(), "DressArt")
    mat_i = hairgen.add_material(g, "DressGen", tex, [255, 255, 255], cull=False)
    mesh_i = len(d["meshes"])
    d["meshes"].append({"name": "DressGen", "primitives": [{"attributes": {
        "POSITION": g.add_accessor(V.astype(np.float32), "VEC3", 5126, 34962, bounds=True), "NORMAL": g.add_accessor(NN.astype(np.float32), "VEC3", 5126, 34962), "TEXCOORD_0": g.add_accessor(UV.astype(np.float32), "VEC2", 5126, 34962),
        "JOINTS_0": g.add_accessor(JJ.astype(np.uint16), "VEC4", 5123, 34962), "WEIGHTS_0": g.add_accessor(WW.astype(np.float32), "VEC4", 5126, 34962)}, "indices": g.add_accessor(np.asarray(TT, np.uint32).reshape(-1), "SCALAR", 5125, 34963), "material": mat_i}]})
    node_i = len(d["nodes"])
    d["nodes"].append({"name": "DressGen", "mesh": mesh_i, "skin": skin_i, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]})
    d["scenes"][0]["nodes"].append(node_i)
    hairgen.add_springs(base, skirt["chains"], comment="Skirt", stiff=0.45, drag=0.45, gravity=0.04, radius=0.03)
    clothgen.add_leg_colliders(base)
    return True
