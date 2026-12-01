# SPDX-License-Identifier: GPL-3.0-or-later
# Clothes for the generated character, from the picture: wherever the picture shows cloth over the body (the torso, the sleeves, the legs,
# the boots) a thin shell is made over the same part of the body and skinned like it; where the figure flares out below the hips a skirt is made
# on chains of bones that sway (spring bones). The garments wear the picture itself as their texture, with skin and hair painted over by the
# nearest cloth colour.
import cv2
import numpy as np

import hairgen
import vrmkit


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


class Mapping:
    """Model coordinates to places on the picture. Height is lined up by the head and the feet; width in the middle (the torso, the hips and the
    legs) uses the same scale as the height, and the arms are stretched so the hands meet."""

    XC = 0.22  # metres from the middle line: the torso zone

    def __init__(self, pic, top, span_m, eye_y=None):
        self.pic = pic
        # lined up by the eyes and the feet when the face is known (ears and horns make the top of the figure a poor guide)
        self.sy = eye_y / max(pic.y1 - pic.eye_row, 1) if (eye_y and getattr(pic, "eye_row", None) is not None) else top / pic.H
        self.sx = self.sy
        self.cx = pic.cx
        self.arm_m = span_m / 2.0
        self.arm_px = (pic.x1 - pic.x0) / 2.0

    def _off(self, x):
        ax = np.abs(x)
        inner = self.XC / self.sy
        outer = inner + (ax - self.XC) * max(self.arm_px - inner, 1.0) / max(self.arm_m - self.XC, 1e-3)
        return np.sign(x) * np.where(ax <= self.XC, ax / self.sy, outer)

    def to_px(self, P):
        px = self.cx - self._off(P[:, 0])
        py = self.pic.y1 - P[:, 1] / self.sy
        return px, py

    def to_model_y(self, py):
        return (self.pic.y1 - py) * self.sy


def cloth_mask(pic):
    hl = pic.hair_like()
    return pic.solid & ~pic.skin & ~hl


def plain_version(tex):
    """The same cut as the picture of the dress, but the colour is the plain colour of the cloth with soft light and shade: for the back."""
    rgb, a = tex[:, :, :3], tex[:, :, 3]
    # the back of a dress has no holes where the front has a neckline: close the cut (a big closing) and fill the inside
    a = cv2.morphologyEx(a, cv2.MORPH_CLOSE, np.ones((31, 31), np.uint8))
    ff = a.copy()
    h_, w_ = ff.shape
    mask = np.zeros((h_ + 2, w_ + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 128)
    a = np.where(ff == 128, a, 255).astype(np.uint8)
    m = a > 128
    if m.sum() < 10:
        return tex
    mean = rgb[m].mean(axis=0)
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (0, 0), 14).astype(np.float32)
    g0 = max(float(gray[m].mean()), 1.0)
    shade = np.clip(gray / g0, 0.7, 1.25) ** 0.6
    out = np.clip(mean[None, None, :] * shade[:, :, None], 0, 255).astype(np.uint8)
    return np.dstack([out, a])


def shell_texture(pic, valid):
    """The picture with cloth colours everywhere and a see-through alpha where the picture shows no cloth: the shell is cut to the artwork."""
    rgb = filled_texture(pic, valid)
    m = (cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 1.2) > 0.5).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))   # no specks
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))  # no pin holes
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = np.zeros(n, bool)
    keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= max(900, int(0.0006 * m.size))
    a = keep[lab].astype(np.uint8) * 255
    out = np.dstack([rgb, a])
    big = max(out.shape[:2])
    if big > 2048:  # keep the texture to a size that games like
        k = 2048.0 / big
        out = cv2.resize(out, (int(out.shape[1] * k), int(out.shape[0] * k)), interpolation=cv2.INTER_AREA)
    return out


def filled_texture(pic, valid):
    """The picture with everything that is not cloth (skin, hair, background) replaced by the nearest cloth colour."""
    inv = (~valid).astype(np.uint8)
    # distance transform: labels point to the nearest zero (valid) pixel
    dist, labels = cv2.distanceTransformWithLabels(inv, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.where(valid)
    if len(ys) == 0:
        return pic.bgr.copy()
    lab_to_color = np.zeros((labels.max() + 1, 3), np.uint8)
    # the label of a valid pixel is its own label; build the table from the valid pixels
    lab_to_color[labels[ys, xs]] = pic.bgr[ys, xs]
    out = lab_to_color[labels]
    out[valid] = pic.bgr[valid]
    return out


def add_clothes(base, pic, prm, opts):
    g, d = base.g, base.g.doc
    surf = hairgen.Surfaces(base)
    top = float(surf.top)
    J = base.pos
    span = 2 * abs(J("leftHand")[0])
    mp = Mapping(pic, top, span, float(J("leftEye")[1]))
    valid = cloth_mask(pic)
    # the body mesh: the skin part
    body_mesh = d["meshes"][1]
    skin_prim = next(p for p in body_mesh["primitives"] if d["materials"][p["material"]]["name"].startswith("N00_000_00_Body"))
    acc = skin_prim["attributes"]
    P = g.read(acc["POSITION"]).astype(np.float64)
    N = g.read(acc["NORMAL"]).astype(np.float64)
    JO = g.read(acc["JOINTS_0"]).astype(np.int64)
    WE = g.read(acc["WEIGHTS_0"]).astype(np.float64)
    T = g.read(skin_prim["indices"]).reshape(-1, 3).astype(np.int64)
    px, py = mp.to_px(P)
    ix = np.clip(px.astype(int), 0, pic.bgr.shape[1] - 1)
    iy = np.clip(py.astype(int), 0, pic.bgr.shape[0] - 1)
    covered = valid[iy, ix]
    # smooth the decision a little so single pixels do not make holes: blur the mask
    blur = cv2.GaussianBlur(valid.astype(np.float32), (0, 0), 3)
    covered = blur[iy, ix] > 0.55
    # not the head, the hands and the feet (bare feet; boots are cloth and stay)
    hand_cut = {}
    for side in ("left", "right"):
        hand_cut[side] = (J(side + "LowerArm"), J(side + "Hand"))
    keep = P[:, 1] < surf.neck_y + 0.01
    for side in ("left", "right"):
        a, b = hand_cut[side]
        ab = b - a
        t = ((P - a) @ ab) / max(ab @ ab, 1e-9)
        near = np.linalg.norm(P - (a + np.clip(t, 0, 1)[:, None] * ab), axis=1) < 0.06
        keep &= ~(near & (t > 0.85)) & ~((P[:, 0] * (1 if side == "left" else -1) < 0) & False)
    # beyond the wrists along x: the hands
    keep &= np.abs(P[:, 0]) < abs(J("leftHand")[0]) - 0.03
    skirt = measure_skirt(base, pic, mp, valid, surf)
    tri_ok = keep[T].all(axis=1)
    # the legs are not dressed (the picture projected on a thigh is stretched): only the boots at the feet, and the skirt covers the rest
    cy_ = P[T][:, :, 1].mean(axis=1)
    tri_ok &= ~((cy_ < J("hips")[1] - 0.02) & (cy_ > float(J("leftFoot")[1]) + 0.14))
    if False:
        # under a skirt the legs stay bare; the boots (near the floor) are kept
        cy = P[T][:, :, 1].mean(axis=1)
        ankle = float(J("leftFoot")[1])
        tri_ok &= ~((cy < J("hips")[1] - 0.02) & (cy > ankle + 0.14))
    Tg = T[tri_ok]
    garment_used = len(Tg) > 40
    verts, normals, uvs, joints, weights, tris = [], [], [], [], [], []
    if garment_used:
        used = np.unique(Tg)
        remap = -np.ones(len(P), np.int64)
        remap[used] = np.arange(len(used))
        shell = P[used] + N[used] * 0.007
        verts.append(shell)
        normals.append(N[used])
        uvs.append(np.stack([px[used] / pic.bgr.shape[1], py[used] / pic.bgr.shape[0]], axis=1))
        joints.append(JO[used])
        weights.append(WE[used])
        tris.append(remap[Tg])

    # ------------------------------------------------------------- the skirt
    chains_all = []
    nverts = sum(len(v) for v in verts)
    new_nodes = []
    skirt_parts = None
    if skirt is not None:
        skirt_parts = build_skirt(base, mp, skirt, pic, new_nodes, nverts)
    nodes_extra = [n for n, _ in new_nodes]
    # a skin: the body's joints and the skirt bones
    body_skin = d["skins"][1]
    joint_nodes = list(body_skin["joints"]) + nodes_extra
    index_of = {n: k for k, n in enumerate(joint_nodes)}
    # the body's own joints were indexed by the body skin: the same order is kept at the start of the new list
    prims_data = []  # (V, N, UV, J, W, T, texture image, name)
    if verts:
        Vv, Nv, Uv = np.concatenate(verts).astype(np.float32), np.concatenate(normals).astype(np.float32), np.concatenate(uvs).astype(np.float32)
        Jv, Wv, Tv = np.concatenate(joints).astype(np.uint16), np.concatenate(weights).astype(np.float32), np.concatenate([t.reshape(-1, 3) for t in tris]).astype(np.uint32)
        tex_front = shell_texture(pic, valid)
        # a triangle that looks to the back (VRM 0.x faces -z) is drawn plain, so the back of the dress is not a copy of the front
        tri_nz = Nv[Tv].mean(axis=1)[:, 2]
        back = tri_nz > 0.15
        prims_data.append((Vv, Nv, Uv, Jv, Wv, Tv[~back], tex_front, "ClothPicture"))
        if back.any():
            prims_data.append((Vv, Nv, Uv, Jv, Wv, Tv[back], plain_version(tex_front), "ClothBack"))
    if skirt_parts is not None:
        sv, sn, suv, sj, sw, st = skirt_parts
        sj = np.vectorize(lambda n: index_of.get(int(n), 0))(sj).astype(np.uint16)
        nA, nR = 28, len(skirt["y"])
        suv = np.array([[0.5 - 0.5 * np.cos((i % nA) / nA * 2 * np.pi), (i // nA) / (nR - 1)] for i in range(len(sv))], np.float32)
        prims_data.append((sv.astype(np.float32), sn.astype(np.float32), suv, sj, sw.astype(np.float32), st.astype(np.uint32), skirt_texture(pic, valid, mp, skirt), "SkirtGradient"))
    if not prims_data:
        return False
    W2 = g.world_positions()
    ibm = np.zeros((len(joint_nodes), 16), np.float32)
    for k, j in enumerate(joint_nodes):
        m = np.eye(4)
        m[:3, 3] = -W2[j]
        ibm[k] = m.T.reshape(16)
    skin_i = len(d["skins"])
    d["skins"].append({"joints": joint_nodes, "inverseBindMatrices": g.add_accessor(ibm, "MAT4")})
    prims = []
    shared = {}
    for V, NN, UV, JJ, WW, TT, img, name in prims_data:
        ok, buf = cv2.imencode(".png", img)
        tex = g.add_texture(buf.tobytes(), name)
        mat_i = hairgen.add_material(g, name, tex, [255, 255, 255], cull=False)
        if img.shape[2] == 3:  # a texture without a see-through part is opaque
            d["materials"][mat_i]["alphaMode"] = "OPAQUE"
            d["materials"][mat_i].pop("alphaCutoff", None)
            mpd = d["extensions"]["VRM"]["materialProperties"][mat_i]
            mpd["keywordMap"] = {}
            mpd["floatProperties"]["_BlendMode"] = 0
            mpd["tagMap"] = {"RenderType": "Opaque"}
            mpd["renderQueue"] = 2000
        d["extensions"]["VRM"]["materialProperties"][mat_i]["floatProperties"]["_CullMode"] = 0
        key = (id(V),)
        if key not in shared:  # the front and the back of the shell use the same points
            shared[key] = {"POSITION": g.add_accessor(V, "VEC3", 5126, 34962, bounds=True), "NORMAL": g.add_accessor(NN, "VEC3", 5126, 34962), "TEXCOORD_0": g.add_accessor(UV, "VEC2", 5126, 34962),
                           "JOINTS_0": g.add_accessor(JJ, "VEC4", 5123, 34962), "WEIGHTS_0": g.add_accessor(WW, "VEC4", 5126, 34962)}
        prims.append({"attributes": dict(shared[key]), "indices": g.add_accessor(TT.reshape(-1), "SCALAR", 5125, 34963), "material": mat_i})
    mesh_i = len(d["meshes"])
    d["meshes"].append({"name": "ClothGen", "primitives": prims})
    node_i = len(d["nodes"])
    d["nodes"].append({"name": "ClothGen", "mesh": mesh_i, "skin": skin_i, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]})
    d["scenes"][0]["nodes"].append(node_i)
    if skirt_parts is not None:
        hairgen.add_springs(base, skirt["chains"], comment="Skirt", stiff=0.45, drag=0.45, gravity=0.04, radius=0.03)
        add_leg_colliders(base)
    return True


def skirt_texture(pic, valid, mp, skirt, size=(1024, 640)):
    """The skirt wears the cloth of the picture, taken from the outer parts of every row (legs, a slit or a tail in the middle cannot get into it):
    the colour of the cloth at that height, soft folds, a lighter band near the top and a darker hem."""
    w, h = size
    ys = np.linspace(skirt["y"][0], skirt["y"][-1], h)
    sil = pic.solid & ~pic.hair_like()
    colour = np.zeros((h, 3), np.float32)
    prev = None
    for i, y in enumerate(ys):
        py = int(np.clip(pic.y1 - y / mp.sy, 0, pic.bgr.shape[0] - 1))
        r = sil[py]
        s_ = e_ = pic.cx
        if r[pic.cx]:
            while s_ > 0 and r[s_ - 1]:
                s_ -= 1
            while e_ < len(r) - 1 and r[e_ + 1]:
                e_ += 1
        samples = []
        width = e_ - s_
        if width > 12:
            band = max(int(0.28 * width), 4)
            for lo, hi in ((s_, s_ + band), (e_ - band, e_)):
                ok = valid[py, lo:hi + 1]
                if ok.sum() > 3:
                    samples.append(pic.bgr[py, lo:hi + 1][ok])
        if samples:
            allp = np.concatenate(samples).astype(np.float32)
            lum = allp.mean(axis=1)
            bright = allp[lum >= np.percentile(lum, 55)]  # the lit cloth: the edge of a gown is in shade, and a dark skirt is not what the picture shows
            prev = np.median(bright, axis=0).astype(np.float32)
        colour[i] = prev if prev is not None else np.array([190, 190, 190], np.float32)
    colour = cv2.GaussianBlur(colour.reshape(h, 1, 3), (1, 0), 5).reshape(h, 3)
    v = np.linspace(0, 1, h)[:, None]
    u = np.linspace(0, 1, w)[None, :]
    folds = 0.93 + 0.07 * np.cos(2 * np.pi * u * 11.0 + v * 2.0) + 0.025 * np.cos(2 * np.pi * u * 29.0)
    band = 1 + 0.10 * np.exp(-((v - 0.06) / 0.05) ** 2) - 0.14 * np.clip((v - 0.94) / 0.06, 0, 1)
    img = colour[:, None, :] * (folds * band)[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def measure_skirt(base, pic, mp, valid, surf):
    """The rings of a skirt (height and half width in metres) if cloth covers the middle line below the hips (a skirt or a gown), else None."""
    J = base.pos
    hips_y = float(J("hips")[1])
    hip_half = surf.torso_at(hips_y)[0]
    sil = pic.solid & ~pic.hair_like()
    rows = []
    for y in np.arange(hips_y - 0.03, 0.03, -0.02):
        py = int(np.clip(pic.y1 - y / mp.sy, 0, pic.bgr.shape[0] - 1))
        cloth_mid = bool(valid[py, max(pic.cx - 2, 0):pic.cx + 3].any())
        r = sil[py]
        s = e = pic.cx
        if r[pic.cx]:
            while s > 0 and r[s - 1]:
                s -= 1
            while e < len(r) - 1 and r[e + 1]:
                e += 1
        rows.append((y, (e - s + 1) * mp.sy / 2.0, cloth_mid))
    # the unbroken run of rows from the hips down where the middle line is cloth
    series = []
    for y, hw, mid in rows:
        if mid:
            series.append((y, hw))
        elif series and series[-1][0] - y > 0.05:
            break
        elif series:
            continue
    if len(series) < 6:
        return None
    hem = series[-1][0]
    n_rings = 7
    ring_y = np.linspace(hips_y + 0.01, hem, n_rings)
    # the silhouette of a gown (train, slit, hands, tail) is not a clean skirt: a smooth flare from the hips to the hem instead, as wide at the hem
    # as the lower part of the dress is (the middle of the widths of the lowest rows, within what a skirt can be)
    low = [hw for y, hw in series if y < hem + 0.35 * (hips_y - hem)]
    hem_w = float(np.median(low)) if low else series[-1][1]
    hem_w = float(np.clip(hem_w, hip_half * 1.1, 0.42))
    t = np.linspace(0, 1, n_rings)
    ring_hw = hip_half * 1.05 + (hem_w - hip_half * 1.05) * (t ** 0.8)
    return {"y": ring_y, "hw": np.array(ring_hw), "chains": []}


def build_skirt(base, mp, sk, pic, new_nodes, vert_offset):
    g = base.g
    J = base.pos
    centre = np.array([J("hips")[0], 0.0, J("hips")[2] + 0.0])
    ring_y, ring_hw = sk["y"], sk["hw"]
    nR, nA = len(ring_y), 28
    M = 12  # chains of bones
    hips_node = base.human["hips"]
    W = g.world_positions()
    hips_w = W[hips_node]
    # bone chains: M chains with three bones each, hanging from the hips at the angles of the chain
    chain_nodes = []
    bone_levels = [1, nR // 2, nR - 1]
    for c in range(M):
        a = c / M * 2 * np.pi
        parent, idx, parent_w = hips_node, [], hips_w
        for lvl in bone_levels:
            hw = ring_hw[lvl]
            p = np.array([centre[0] + hw * np.cos(a), ring_y[lvl], centre[2] + hw * 0.92 * np.sin(a)])
            ni = g.add_node(f"J_Sec_Skirt{c}_{len(idx) + 1}", parent, p, parent_w)
            new_nodes.append((ni, p))
            parent, parent_w = ni, p
            idx.append(ni)
        chain_nodes.append(idx)
    sk["chains"] = chain_nodes
    verts, normals, uvs, joints, weights, tris = [], [], [], [], [], []
    for r in range(nR):
        for k in range(nA):
            a = k / nA * 2 * np.pi
            hw = ring_hw[r]
            p = np.array([centre[0] + hw * np.cos(a), ring_y[r], centre[2] + hw * 0.92 * np.sin(a)])
            verts.append(p)
            n = np.array([np.cos(a), -0.15, np.sin(a)])
            normals.append(n / np.linalg.norm(n))
            px, py = mp.to_px(p[None, :])
            uvs.append([px[0] / pic.bgr.shape[1], py[0] / pic.bgr.shape[0]])
            # weights: the two nearest chains by angle, and the bones above and below along the height
            pos = a / (2 * np.pi) * M
            c0 = int(np.floor(pos)) % M
            c1 = (c0 + 1) % M
            f = pos - np.floor(pos)
            j, w = {}, {}

            def add(node, wt):
                w[node] = w.get(node, 0.0) + wt

            # level along the height: 0 at the waist ring (hips only), then the bones
            if r == 0:
                add(hips_node, 1.0)
            else:
                lv = np.interp(r, bone_levels, [0, 1, 2])
                lo = int(np.floor(lv))
                t = lv - lo
                lo = min(lo, 2)
                hi = min(lo + 1, 2)
                for cc, cw in ((c0, 1 - f), (c1, f)):
                    add(chain_nodes[cc][lo], cw * (1 - t))
                    add(chain_nodes[cc][hi], cw * t)
            items = sorted(w.items(), key=lambda q: -q[1])[:4]
            tot = sum(x for _, x in items)
            jj = [n for n, _ in items] + [hips_node] * (4 - len(items))
            ww = [x / tot for _, x in items] + [0.0] * (4 - len(items))
            joints.append(jj)
            weights.append(ww)
    for r in range(nR - 1):
        for k in range(nA):
            a, b = r * nA + k, r * nA + (k + 1) % nA
            c, d2 = (r + 1) * nA + k, (r + 1) * nA + (k + 1) % nA
            tris += [[a, c, b], [b, c, d2]]
    return (np.array(verts), np.array(normals), np.array(uvs), np.array(joints), np.array(weights), np.array(tris))


def add_leg_colliders(base):
    sa = base.g.doc["extensions"]["VRM"]["secondaryAnimation"]
    h = base.human
    groups = sa.setdefault("colliderGroups", [])
    for side in ("left", "right"):
        for bone, offs, r in (("UpperLeg", [(0, -0.08, 0), (0, -0.2, 0)], 0.085), ("LowerLeg", [(0, -0.1, 0), (0, -0.25, 0)], 0.065)):
            groups.append({"node": h[side + bone], "colliders": [{"offset": {"x": o[0], "y": o[1], "z": o[2]}, "radius": r} for o in offs]})
    for gr in sa["boneGroups"]:
        if gr.get("comment") == "Bust":
            continue
        gr["colliderGroups"] = list(range(len(groups)))
