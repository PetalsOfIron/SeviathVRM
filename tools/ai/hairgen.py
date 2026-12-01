# SPDX-License-Identifier: GPL-3.0-or-later
# Hair for the generated character: strands (flat ribbons with pointed tips) on chains of bones that sway as spring bones, a fringe, and the
# colour, length and volume taken from the picture. The strands keep out of the body.
import cv2
import numpy as np

import vrmkit


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


class Surfaces:
    """Where the head and the body are, so the hair can stay outside them."""

    def __init__(self, base):
        g = base.g
        pts = []
        for pr in base.prims:
            pts.append(g.read(pr["attributes"]["POSITION"]))
        # the same accessor is listed once
        seen, uniq = set(), []
        for pr in base.prims:
            a = pr["attributes"]["POSITION"]
            if a not in seen:
                seen.add(a)
                uniq.append(g.read(a))
        self.face = uniq[0]  # the face mesh comes first
        self.body = np.concatenate(uniq[1:]) if len(uniq) > 1 else uniq[0]
        J = base.pos
        self.neck_y = J("neck")[1]
        self.head = J("head")
        self.shoulder_x = abs(J("leftShoulder")[0])
        # the torso: for every height the half width and the front and back of the body (arms and hands left out)
        torso = self.body[np.abs(self.body[:, 0]) < 0.16]
        torso = np.concatenate([torso, self.face[self.face[:, 1] < self.neck_y + 0.02]]) if len(self.face) else torso
        self.bins = {}
        for y in np.arange(0.0, 2.0, 0.01):
            m = torso[(torso[:, 1] >= y - 0.01) & (torso[:, 1] < y + 0.01)]
            if len(m) > 6:
                self.bins[round(y, 2)] = (np.abs(m[:, 0]).max(), m[:, 2].min(), m[:, 2].max())
        hv = self.face[self.face[:, 1] > self.neck_y + 0.03]
        self.hmin, self.hmax = hv.min(axis=0), hv.max(axis=0)
        self.c = (self.hmin + self.hmax) / 2
        self.top = self.hmax[1]
        front = self.face[(self.face[:, 2] < self.c[2] - 0.03) & (self.face[:, 1] > self.head[1] - 0.03)]
        self.chin_y = float(front[:, 1].min()) if len(front) else float(self.hmin[1] + 0.05)

    def torso_at(self, y):
        k = round(float(np.clip(y, 0.0, 1.99)), 2)
        for d in range(0, 40):
            for kk in (round(k - d * 0.01, 2), round(k + d * 0.01, 2)):
                if kk in self.bins:
                    return self.bins[kk]
        return (0.1, -0.07, 0.07)

    def front_z(self, x, y):
        """The front of the face at a place (the smallest z, VRM 0.x faces -z), or None."""
        m = (np.abs(self.face[:, 0] - x) < 0.012) & (np.abs(self.face[:, 1] - y) < 0.012)
        return float(self.face[m, 2].min()) if m.any() else None


def push_out(p, surf, side, margin=0.012):
    """Move a point out of the body. `side` is -1 for in front of the body, +1 for behind it."""
    x, y, z = p
    if y > surf.neck_y + 0.045:  # the head is handled by the shape of the strand
        return p
    ex, zf, zb = surf.torso_at(y)
    if abs(x) < ex + margin and zf - margin < z < zb + margin:
        z = zf - margin if side < 0 else zb + margin
    return np.array([x, y, z])


def hair_texture(color, size=(512, 2048)):
    """A strand: darker at the root, lighter at the tip, soft streaks, and a pointed tip (see-through outside it)."""
    w, h = size
    c = np.array(color[::-1], np.float32)  # BGR
    v = np.linspace(0, 1, h)[:, None]
    u = np.linspace(0, 1, w)[None, :]
    shade = 0.72 + 0.38 * v  # root darker, tip lighter
    streak = 1.0 + 0.10 * np.sin(u * np.pi * 14.0 + v * 3.0) + 0.05 * np.sin(u * np.pi * 37.0) + 0.04 * np.sin(u * np.pi * 91.0 + v * 9.0)
    highlight = 1.0 + 0.30 * np.exp(-((v - 0.28) / 0.07) ** 2)
    img = c[None, None, :] * (shade * streak * highlight)[:, :, None]
    img = np.clip(img, 0, 255)
    half = (1.0 - v ** 2.2) * 0.5
    alpha = (np.abs(u - 0.5) <= half) & (v < 0.995)
    a = (alpha * 255).astype(np.uint8)
    # the first rows (the root) are wider than the tip: the ribbons are cut to the pointed shape by this
    return np.dstack([img.astype(np.uint8), a])


def make_png(bgra):
    ok, buf = cv2.imencode(".png", bgra)
    return buf.tobytes()


def measure_hair(pic, base_surf, model_height):
    """Length, fullness and fringe of the hair on the picture."""
    hl = pic.hair_like()
    # the chin: the lowest skin row in the middle of the head
    face = pic.region(0.05, 0.3, max(int(0.08 * pic.H), 16), pic.skin)
    rows = np.where(face.any(axis=1))[0]
    chin_row = int(rows.max()) if len(rows) > 10 else pic.row(0.14)
    if getattr(pic, "chin_row", None) is not None:
        chin_row = pic.chin_row
    band = pic.region(0.0, 1.0, int(0.22 * pic.H), hl)
    below = np.where(band[chin_row:].sum(axis=1) > 5)[0]
    length = (below.max() / pic.H) if len(below) else 0.0
    # contiguous from the chin
    run = 0
    for i, c in enumerate(band[chin_row:].sum(axis=1)):
        if c > 5:
            run = i
        elif i - run > int(0.02 * pic.H):
            break
    length = run / pic.H
    # fullness: hair next to the face at the chin row against the face width
    row = band[chin_row]
    xs = np.where(hl[chin_row])[0]
    fullness = float(np.clip((xs.max() - xs.min()) / max(0.16 * pic.H, 1), 0.5, 2.0)) if len(xs) > 4 else 1.0
    # the fringe: hair-coloured pixels on the forehead (between the top and the eye line)
    if getattr(pic, "chin_row", None) is not None:
        ew = max(float(pic.face["eye_w"]), 8.0)
        fore = np.zeros_like(pic.solid)
        fore[int(pic.eye_row - 2.0 * ew):int(pic.eye_row - 0.7 * ew), int(pic.cx - 1.2 * ew):int(pic.cx + 1.2 * ew)] = True
        fore &= pic.solid
    else:
        fore = pic.region(0.075, 0.105, max(int(0.045 * pic.H), 10), pic.solid)
    fringe = float((fore & hl).sum() / max(fore.sum(), 1))
    return {"length": float(length) * model_height, "fullness": fullness, "fringe": fringe}


def add_hair(base, pic, prm, opts):
    g, d = base.g, base.g.doc
    surf = Surfaces(base)
    H = float(surf.top)  # the figure's height in metres
    hm = measure_hair(pic, surf, H)
    length = float(opts.get("hair_length", hm["length"]))
    length = float(np.clip(length, 0.0, 1.1))
    full = float(opts.get("hair_fullness", hm["fullness"]))
    bangs = float(opts.get("bangs", 1.0 if hm["fringe"] > 0.25 else 0.0))
    color = pic.colors.get("hair") or [90, 70, 60]
    rng = np.random.default_rng(int(opts.get("seed", 1)))
    c, top = surf.c, surf.top
    rx, rz = (surf.hmax[0] - surf.hmin[0]) / 2, (surf.hmax[2] - surf.hmin[2]) / 2
    chin_y = surf.chin_y
    ring_y = c[1] + 0.35 * (top - c[1])
    eye_y = base.pos("leftEye")[1]
    strands = []  # each: dict(points (K+1,3), width)

    def strand(phi, y_tip, width, side, ring_off=0.0, bulge=0.012, wave=0.0, phase=0.0):
        sp, cp = np.sin(phi), np.cos(phi)
        n = 9
        pts = []
        for k in range(n + 1):
            s = k / n
            y = ring_y + (y_tip - ring_y) * s
            # on the head the strand follows its shape (a rounder head at the top); below it falls straight with a little bulge
            yy = min(max(y, chin_y), top)
            t = np.clip((yy - c[1]) / max(top - c[1], 1e-3), -1, 1)
            e = np.sqrt(max(1 - t * t, 0.15))
            r_x, r_z = (rx + 0.012 + ring_off) * e, (rz + 0.012 + ring_off) * e
            if y < chin_y:  # below the head: keep the width of the neck-to-shoulder, flare a little
                r_x = (rx + 0.012 + ring_off) * 0.8 + bulge * np.sin(np.pi * min(s * 1.4, 1))
                r_z = (rz + 0.012 + ring_off) * 0.8 + bulge * np.sin(np.pi * min(s * 1.4, 1))
            x = c[0] + sp * r_x
            z = c[2] - cp * r_z
            # waves: the strand swings from side to side, more and more towards the tip (the head is the same direction as the ring)
            lat = wave * np.sin(2 * np.pi * (1.7 * s + phase)) * min(s * 2.2, 1.0) if y < chin_y + 0.02 else 0.0
            x += cp * lat
            z += sp * lat
            p = push_out(np.array([x, y, z]), surf, side)
            pts.append(p)
        strands.append({"pts": np.array(pts), "w": width})

    y_tip_base = chin_y - length
    # the back and the sides: a ring of strands, two layers for volume
    wave_amp = opts.get("hair_wave")
    if wave_amp is None:
        t = (opts.get("prompt") or "").lower()
        wave_amp = 0.022 if any(w in t for w in ("wavy", "curly", "curls", "waves")) else (0.004 if "straight" in t else 0.011)
    n_ring = int(58 + 16 * full)
    clump_phase = rng.random(64) * 1.0
    for layer, off in enumerate((0.0, 0.012 * full, 0.026 * full)):
        for i in range(n_ring):
            phi = (i + 0.37 * layer) / n_ring * 2 * np.pi - np.pi
            if abs(phi) < np.radians(58):
                continue  # the face and its sides stay open
            front = abs(phi) < np.radians(85)
            side = -1 if front else 1
            # locks: a few neighbouring strands share a wave and a length, so the hair falls in clumps
            clump = i // 4
            ln_clump = 0.82 + 0.18 * ((np.sin(clump * 1.9 + layer) + 1) / 2)
            ln = length * ln_clump * (0.93 + 0.07 * rng.random()) * (0.55 if front else 1.0) + (0.04 if front else 0)
            if layer == 2:  # the outer layer is a little shorter, so the tips are staggered
                ln *= 0.88
            strand(phi, chin_y - ln if length > 0.02 else chin_y + 0.005, 0.022 + 0.008 * rng.random(), side, ring_off=off,
                   wave=wave_amp * (0.8 + 0.4 * rng.random()), phase=clump_phase[clump % 64] + 0.05 * rng.random())
    # the fringe over the forehead
    fringe_n = int(16 * bangs)
    for i in range(fringe_n):
        xs = (i + 0.5) / fringe_n * 2 - 1
        xx = c[0] + xs * rx * 0.85
        fz = surf.front_z(xx, eye_y + 0.08) or (c[2] - rz)
        y_root = top - 0.035
        y_tip = eye_y + 0.035 + 0.02 * (1 - abs(xs))
        pts = []
        for k in range(7):
            s = k / 6
            y = y_root + (y_tip - y_root) * s
            fz_k = surf.front_z(xx, y) or fz
            z = min(fz_k, c[2] - rz * 0.6) - 0.012 - 0.01 * np.sin(np.pi * s)
            pts.append([xx + xs * 0.012 * s, y, z])
        strands.append({"pts": np.array(pts), "w": 0.022 + 0.008 * rng.random()})

    if not strands:
        return False
    # ------------------------------------------------------------- the mesh and the bones
    nodes = d["nodes"]
    head_i = base.human["head"]
    W = g.world_positions()
    verts, normals, uvs, joints, weights, tris = [], [], [], [], [], []
    chains = []  # node indices of the bones of every strand
    new_nodes = []
    for si, st in enumerate(strands):
        pts = st["pts"]
        # bones at every second point (from the third on): the root part stays with the head
        bone_pts = list(range(2, len(pts), 2))
        parent, idx = head_i, []
        parent_w = W[head_i]
        for k in bone_pts:
            ni = g.add_node(f"J_Sec_Hair{si}_{len(idx) + 1}", parent, pts[k], parent_w)
            parent_w = pts[k]
            parent = ni
            idx.append(ni)
            new_nodes.append((ni, pts[k]))
        chains.append(idx)
        # the ribbon: a strip along the points
        tang = unit(np.gradient(pts, axis=0))
        outward = unit(np.stack([pts[:, 0] - c[0], np.zeros(len(pts)), pts[:, 2] - c[2]], axis=1))
        side_dir = unit(np.cross(tang, outward))
        base_i = len(verts)
        for k, p in enumerate(pts):
            v = k / (len(pts) - 1)
            wk = st["w"] * 0.5
            for sgn, u in ((-1, 0.0), (1, 1.0)):
                verts.append(p + side_dir[k] * wk * sgn)
                normals.append(outward[k])
                uvs.append([u, v])
                # weights: between the bones before and after this point
                j, w = [head_i, 0, 0, 0], [1.0, 0, 0, 0]
                # position along the bone chain
                kk = k
                bones = idx
                if kk >= bone_pts[0]:
                    pos = (kk - bone_pts[0]) / 2.0
                    a = int(np.floor(pos))
                    t = pos - a
                    a = min(a, len(bones) - 1)
                    b = min(a + 1, len(bones) - 1)
                    j = [bones[a], bones[b], 0, 0]
                    w = [1 - t, t, 0, 0] if a != b else [1.0, 0, 0, 0]
                else:
                    t = kk / bone_pts[0]
                    j = [head_i, bones[0], 0, 0]
                    w = [1 - t * 0.5, t * 0.5, 0, 0]
                joints.append(j)
                weights.append(w)
        for k in range(len(pts) - 1):
            a, b, c2, d2 = base_i + 2 * k, base_i + 2 * k + 1, base_i + 2 * k + 2, base_i + 2 * k + 3
            tris += [[a, b, c2], [b, d2, c2]]
    verts = np.array(verts, np.float32)
    normals = np.array(normals, np.float32)
    uvs = np.array(uvs, np.float32)
    tris = np.array(tris, np.uint32)
    # both sides are drawn: the material is double sided

    # a skin of its own: the joints of the body and the new bones
    body_skin = d["skins"][1]
    joint_nodes = list(body_skin["joints"]) + [n for n, _ in new_nodes]
    W2 = g.world_positions()
    ibm = np.zeros((len(joint_nodes), 16), np.float32)
    for k, j in enumerate(joint_nodes):
        m = np.eye(4)
        m[:3, 3] = -W2[j]
        ibm[k] = m.T.reshape(16)
    index_of = {n: k for k, n in enumerate(joint_nodes)}
    J4 = np.array([[index_of[j] if j in index_of else 0 for j in row] for row in joints], np.uint16)
    W4 = np.array(weights, np.float32)
    ibm_acc = g.add_accessor(ibm, "MAT4")
    skin_i = len(d["skins"])
    d["skins"].append({"joints": joint_nodes, "inverseBindMatrices": ibm_acc})
    pos_acc = g.add_accessor(verts, "VEC3", 5126, 34962, bounds=True)
    nor_acc = g.add_accessor(normals, "VEC3", 5126, 34962)
    uv_acc = g.add_accessor(uvs, "VEC2", 5126, 34962)
    j_acc = g.add_accessor(J4, "VEC4", 5123, 34962)
    w_acc = g.add_accessor(W4, "VEC4", 5126, 34962)
    i_acc = g.add_accessor(tris.reshape(-1), "SCALAR", 5125, 34963)
    # the material (a copy of the VRoid hair material with the generated strand picture)
    tex = g.add_texture(make_png(hair_texture(color)), "HairStrand")
    mat_i = add_material(g, "HairGen", tex, color, cull=False)
    mesh_i = len(d["meshes"])
    d["meshes"].append({"name": "HairGen", "primitives": [{"attributes": {"POSITION": pos_acc, "NORMAL": nor_acc, "TEXCOORD_0": uv_acc, "JOINTS_0": j_acc, "WEIGHTS_0": w_acc}, "indices": i_acc, "material": mat_i}]})
    node_i = len(d["nodes"])
    d["nodes"].append({"name": "HairGen", "mesh": mesh_i, "skin": skin_i, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]})
    d["scenes"][0]["nodes"].append(node_i)
    # the cap that the base has gets the hair colour too
    recolor_cap(g, base, color)
    # spring bones
    add_springs(base, chains, hair=True)
    add_head_colliders(base, surf)
    return True


def add_material(g, name, tex, color, cull=False, mtoon_from=8, outline=None, shade=(0.62, 0.6, 0.7)):
    d = g.doc
    mi = len(d["materials"])
    d["materials"].append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": [1, 1, 1, 1], "baseColorTexture": {"index": tex}, "metallicFactor": 0.0, "roughnessFactor": 0.9}, "alphaMode": "MASK", "alphaCutoff": 0.5, "doubleSided": not cull, "extensions": {"KHR_materials_unlit": {}}})
    src = d["extensions"]["VRM"]["materialProperties"][mtoon_from]
    mp = json_copy(src)
    mp["name"] = name
    mp["textureProperties"] = {"_MainTex": tex, "_ShadeTexture": tex}
    mp["keywordMap"] = {"_ALPHATEST_ON": True}
    mp["floatProperties"]["_CullMode"] = 2 if cull else 0
    mp["vectorProperties"]["_ShadeColor"] = [shade[0], shade[1], shade[2], 1]
    mp["vectorProperties"]["_EmissionColor"] = [0, 0, 0, 1]
    # an outline like the VRoid skin has: it separates the layers of hair and cloth (the lighter the colour, the less dark the line)
    oc = outline if outline is not None else [0.27, 0.09, 0.13]
    # (an outline on a surface that is seen from both sides fills the whole surface: only single sided parts get one)
    mp["floatProperties"]["_OutlineWidthMode"] = 0 if not cull else 1
    mp["floatProperties"]["_OutlineWidth"] = 0.05
    mp["floatProperties"]["_OutlineColorMode"] = 1
    mp["floatProperties"]["_OutlineLightingMix"] = 0.6
    mp["vectorProperties"]["_OutlineColor"] = [oc[0], oc[1], oc[2], 1]
    mp["floatProperties"]["_ShadeToony"] = 0.8
    mp["floatProperties"]["_ShadeShift"] = -0.25
    d["extensions"]["VRM"]["materialProperties"].append(mp)
    return mi


def json_copy(x):
    import json
    return json.loads(json.dumps(x))


def recolor_cap(g, base, color):
    """The cap of short hair that the base body has: the same colour as the strands."""
    d = g.doc
    mp = d["extensions"]["VRM"]["materialProperties"][8]
    tex = mp["textureProperties"].get("_MainTex")
    if tex is None:
        return
    img_i = d["textures"][tex]["source"]
    img = cv2.imdecode(np.frombuffer(g.image_bytes(img_i), np.uint8), cv2.IMREAD_UNCHANGED)
    if img is None:
        return
    a = img[:, :, 3] if img.shape[2] == 4 else np.full(img.shape[:2], 255, np.uint8)
    lab = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2LAB).astype(np.float32)
    live = a > 128
    mean = lab[live].mean(axis=0)
    t = cv2.cvtColor(np.uint8([[color[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(np.float32)
    lab[:, :, 0] += (t[0] - mean[0]) * 0.9
    lab[:, :, 1] = lab[:, :, 1] - mean[1] + t[1]
    lab[:, :, 2] = lab[:, :, 2] - mean[2] + t[2]
    out = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
    out = np.dstack([out, a])
    g.replace_image(img_i, make_png(out))
    mp["vectorProperties"]["_EmissionColor"] = [0, 0, 0, 1]


def add_springs(base, chains, hair=True, comment="Hair", stiff=0.55, drag=0.4, gravity=0.0, radius=0.02):
    sa = base.g.doc["extensions"]["VRM"]["secondaryAnimation"]
    roots = [c[0] for c in chains if c]
    if not roots:
        return
    sa["boneGroups"].append({"comment": comment, "stiffiness": stiff, "gravityPower": gravity, "gravityDir": {"x": 0, "y": -1, "z": 0}, "dragForce": drag, "center": -1, "hitRadius": radius, "bones": roots, "colliderGroups": list(range(len(sa.get("colliderGroups", []))))})


def add_head_colliders(base, surf):
    sa = base.g.doc["extensions"]["VRM"]["secondaryAnimation"]
    if sa.get("colliderGroups"):
        return
    J = base.pos
    h = base.human
    W = base.g.world_positions()

    def group(bone, spheres):
        n = h[bone]
        return {"node": n, "colliders": [{"offset": {"x": float(o[0]), "y": float(o[1]), "z": float(o[2])}, "radius": float(r)} for o, r in spheres]}

    head_c = surf.c - W[h["head"]]
    sa["colliderGroups"] = [
        group("head", [(head_c, max(surf.hmax[0] - surf.hmin[0], surf.hmax[2] - surf.hmin[2]) / 2 * 0.92)]),
        group("neck", [(np.array([0, 0.0, 0.0]), 0.05)]),
        group("upperChest", [(np.array([0, 0.0, 0.0]), 0.1), (np.array([0.09, 0.0, 0.0]), 0.06), (np.array([-0.09, 0.0, 0.0]), 0.06)]),
        group("chest", [(np.array([0, 0.0, 0.0]), 0.105)]),
        group("spine", [(np.array([0, 0.0, 0.0]), 0.1)]),
        group("hips", [(np.array([0.05, -0.02, 0.0]), 0.1), (np.array([-0.05, -0.02, 0.0]), 0.1)]),
    ]
    for gr in sa["boneGroups"]:
        if gr.get("comment") == "Bust":
            continue
        gr["colliderGroups"] = list(range(len(sa["colliderGroups"])))
