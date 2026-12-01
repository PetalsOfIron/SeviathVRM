# SPDX-License-Identifier: GPL-3.0-or-later
# Ears and tails for characters that have them (cat, fox, wolf, bunny, demon; elf ears), chosen by the words of the prompt. Animal ears and tails
# are meshes on bones with spring bones (they sway and have physics); elf ears reshape the ears of the face mesh.
import re

import cv2
import numpy as np

import hairgen
import vrmkit


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-9)


def parse(prompt):
    t = (prompt or "").lower()
    kinds = {}
    for animal, words in (("cat", ["cat", "neko", "kitten", "catgirl"]), ("fox", ["fox", "kitsune"]), ("wolf", ["wolf", "dog", "inu"]), ("bunny", ["bunny", "rabbit", "usagi"]), ("demon", ["demon", "succubus", "devil", "imp"]), ("dragon", ["dragon"])):
        if any(re.search(r"\b" + w, t) for w in words):
            kinds["animal"] = animal
            break
    kinds["ears"] = "animal" in kinds and kinds["animal"] != "demon" and kinds["animal"] != "dragon" and not re.search(r"no (animal )?ears", t)
    kinds["tail"] = bool(re.search(r"\btail", t)) or ("animal" in kinds and kinds["animal"] in ("cat", "fox", "wolf", "demon", "dragon") and "no tail" not in t)
    kinds["elf"] = bool(re.search(r"\b(elf|elven|pointed ears|fae|fairy)", t)) and not kinds["ears"]
    return kinds


def emit(base, name, V, N, UV, JN, WT, T, img, new_nodes, cull=False):
    """Add a skinned mesh made of vertices skinned to node indices `JN` (n,4); `new_nodes` are the nodes added for it."""
    g, d = base.g, base.g.doc
    body_skin = d["skins"][1]
    joint_nodes = list(body_skin["joints"]) + list(new_nodes)
    index_of = {n: k for k, n in enumerate(joint_nodes)}
    J4 = np.array([[index_of.get(int(j), 0) for j in row] for row in JN], np.uint16)
    W2 = g.world_positions()
    ibm = np.zeros((len(joint_nodes), 16), np.float32)
    for k, j in enumerate(joint_nodes):
        m = np.eye(4)
        m[:3, 3] = -W2[j]
        ibm[k] = m.T.reshape(16)
    skin_i = len(d["skins"])
    d["skins"].append({"joints": joint_nodes, "inverseBindMatrices": g.add_accessor(ibm, "MAT4")})
    ok, buf = cv2.imencode(".png", img)
    tex = g.add_texture(buf.tobytes(), name)
    mat_i = hairgen.add_material(g, name, tex, [255, 255, 255], cull=cull)
    mesh_i = len(d["meshes"])
    d["meshes"].append({"name": name, "primitives": [{"attributes": {
        "POSITION": g.add_accessor(V.astype(np.float32), "VEC3", 5126, 34962, bounds=True), "NORMAL": g.add_accessor(N.astype(np.float32), "VEC3", 5126, 34962),
        "TEXCOORD_0": g.add_accessor(UV.astype(np.float32), "VEC2", 5126, 34962), "JOINTS_0": g.add_accessor(J4, "VEC4", 5123, 34962), "WEIGHTS_0": g.add_accessor(WT.astype(np.float32), "VEC4", 5126, 34962)},
        "indices": g.add_accessor(np.asarray(T, np.uint32).reshape(-1), "SCALAR", 5125, 34963), "material": mat_i}]})
    node_i = len(d["nodes"])
    d["nodes"].append({"name": name, "mesh": mesh_i, "skin": skin_i, "translation": [0, 0, 0], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]})
    d["scenes"][0]["nodes"].append(node_i)
    return mat_i


def ear_texture(color, inner=(180, 150, 235), size=(512, 1024)):
    w, h = size
    v = np.linspace(0, 1, h)[:, None]
    u = np.linspace(0, 1, w)[None, :]
    base = np.array(color[::-1], np.float32)
    img = np.ones((h, w, 3), np.float32) * base
    inner_mask = (np.abs(u - 0.5) < (1 - v ** 1.3) * 0.5 * 0.62) & (v > 0.12) & (v < 0.9)
    img = np.where(inner_mask[:, :, None], np.array(inner[::-1], np.float32) * 0.5 + base * 0.5, img)
    img *= (0.85 + 0.2 * v)[:, :, None]
    alpha = ((np.abs(u - 0.5) <= (1 - v ** 1.3) * 0.5) & (v < 0.995)) * 255
    return np.dstack([np.clip(img, 0, 255).astype(np.uint8), alpha.astype(np.uint8)])


def add_animal_ears(base, surf, color, kind):
    g = base.g
    head_i = base.human["head"]
    W = g.world_positions()
    c, top = surf.c, surf.top
    rx = (surf.hmax[0] - surf.hmin[0]) / 2
    sizes = {"cat": (0.095, 0.085), "fox": (0.12, 0.09), "wolf": (0.1, 0.085), "bunny": (0.26, 0.07)}
    h, w0 = sizes.get(kind, (0.1, 0.085))
    V, Nn, UV, JN, WT, T = [], [], [], [], [], []
    new_nodes, chains = [], []
    for side in (-1, 1):
        b = np.array([c[0] + side * rx * (0.62 if kind != "bunny" else 0.4), top - 0.03, c[2] + 0.005])
        lean = np.array([side * (0.025 if kind != "bunny" else 0.01), 1.0, 0.04 if kind == "bunny" else -0.02])
        tip = b + unit(lean) * h
        n = unit(np.array([side * 0.35, 0.1, -0.9]))  # the ear faces to the front and a little outward
        width_dir = unit(np.cross(np.array([0, 1.0, 0]), n))
        mid = (b + tip) / 2 + n * (-0.004)
        n1 = g.add_node(f"J_Sec_Ear{side}_1", head_i, mid, W[head_i])
        n2 = g.add_node(f"J_Sec_Ear{side}_2", n1, tip, mid)
        new_nodes += [n1, n2]
        chains.append([n1, n2])
        S = 6
        base_i = len(V)
        for k in range(S + 1):
            s = k / S
            p = b + (tip - b) * s + n * (0.012 * np.sin(np.pi * s) * (-1 if kind == "bunny" else 0.5))
            half = w0 * 0.5 * (1 - s ** 1.3 * (0.97 if kind != "bunny" else 0.5))
            for sg, u in ((-1, 0.0), (1, 1.0)):
                V.append(p + width_dir * half * sg)
                Nn.append(n)
                UV.append([u, 1 - s])
                if s < 0.25:
                    JN.append([head_i, n1, 0, 0])
                    WT.append([1 - s * 2, s * 2, 0, 0])
                else:
                    t = (s - 0.25) / 0.75
                    JN.append([n1, n2, 0, 0])
                    WT.append([1 - t, t, 0, 0])
        for k in range(S):
            a, b2, c2, d2 = base_i + 2 * k, base_i + 2 * k + 1, base_i + 2 * k + 2, base_i + 2 * k + 3
            T += [[a, b2, c2], [b2, d2, c2]]
    if not V:
        return
    # the texture is drawn from the root (bottom) to the tip: v is flipped above (1 - s)
    emit(base, "EarsGen", np.array(V), np.array(Nn), np.array(UV), np.array(JN), np.array(WT), np.array(T), ear_texture(color), new_nodes, cull=False)
    hairgen.add_springs(base, chains, comment="Ears", stiff=0.7, drag=0.5, gravity=0.0, radius=0.02)


def tail_texture(color, kind, size=(256, 512)):
    w, h = size
    v = np.linspace(0, 1, h)[:, None]
    base = np.array(color[::-1], np.float32)
    img = np.ones((h, w, 3), np.float32) * base
    img *= (0.8 + 0.25 * v)[:, :, None]
    if kind == "fox":
        tip = np.clip((v - 0.78) / 0.12, 0, 1)
        img = img * (1 - tip[:, :, None]) + np.array([245, 245, 245], np.float32) * tip[:, :, None]
    u = np.linspace(0, 1, w)[None, :]
    img *= (0.95 + 0.05 * np.sin(u * np.pi * 8))[:, :, None]
    return np.clip(img, 0, 255).astype(np.uint8)


def add_tail(base, surf, color, kind):
    g = base.g
    hips_i = base.human["hips"]
    W = g.world_positions()
    hp = W[hips_i]
    L = {"cat": 0.5, "fox": 0.62, "wolf": 0.55, "demon": 0.5, "dragon": 0.7}.get(kind, 0.5)
    r0 = {"cat": 0.022, "fox": 0.04, "wolf": 0.035, "demon": 0.012, "dragon": 0.04}.get(kind, 0.025)
    rings, sides = 10, 8
    p0 = hp + np.array([0, -0.045, 0.085])
    pts = np.array([p0 + L * np.array([0, 0.30 * (s / (rings - 1)) - 0.62 * (s / (rings - 1)) ** 2, 0.62 * (s / (rings - 1))]) for s in range(rings)])
    nodes, parent, pw = [], hips_i, hp
    for k in range(1, rings):
        ni = g.add_node(f"J_Sec_Tail_{k}", parent, pts[k], pw)
        nodes.append(ni)
        parent, pw = ni, pts[k]
    tang = unit(np.gradient(pts, axis=0))
    V, Nn, UV, JN, WT, T = [], [], [], [], [], []
    for i in range(rings):
        s = i / (rings - 1)
        r = r0 * (1 - 0.45 * s) if kind in ("cat", "demon") else r0 * (0.55 + 0.9 * np.sin(np.pi * min(s * 0.85 + 0.1, 1.0))) * (1 - 0.35 * s)
        a1 = unit(np.cross(tang[i], np.array([1.0, 0, 0])))
        a2 = unit(np.cross(tang[i], a1))
        for k in range(sides):
            th = k / sides * 2 * np.pi
            off = a1 * np.cos(th) + a2 * np.sin(th)
            V.append(pts[i] + off * r)
            Nn.append(off)
            UV.append([k / sides, s])
            if i == 0:
                JN.append([hips_i, 0, 0, 0])
                WT.append([1, 0, 0, 0])
            elif i == 1:
                JN.append([hips_i, nodes[0], 0, 0])
                WT.append([0.5, 0.5, 0, 0])
            else:
                JN.append([nodes[i - 2], nodes[i - 1], 0, 0])
                WT.append([0.5, 0.5, 0, 0])
    for i in range(rings - 1):
        for k in range(sides):
            a, b2 = i * sides + k, i * sides + (k + 1) % sides
            c2, d2 = (i + 1) * sides + k, (i + 1) * sides + (k + 1) % sides
            T += [[a, c2, b2], [b2, c2, d2]]
    emit(base, "TailGen", np.array(V), np.array(Nn), np.array(UV), np.array(JN), np.array(WT), np.array(T), tail_texture(color, kind), nodes, cull=True)
    hairgen.add_springs(base, [nodes], comment="Tail", stiff=0.3, drag=0.35, gravity=0.08, radius=0.04)


def add_elf_ears(base, surf):
    """Longer, pointed ears: the points of the ears of the face mesh are pulled out and up."""
    g = base.g
    acc = base.prims[0]["attributes"]["POSITION"]
    P = g.read(acc).astype(np.float64)
    c = surf.c
    rx = (surf.hmax[0] - surf.hmin[0]) / 2
    ear_y = c[1] - 0.005
    for side in (-1, 1):
        ear_c = np.array([c[0] + side * (rx + 0.0), ear_y, c[2] + 0.015])
        d = np.linalg.norm((P - ear_c) * np.array([1.0, 0.8, 0.8]), axis=1)
        sel = (side * (P[:, 0] - c[0]) > rx * 0.88) & (d < 0.06)
        w = np.exp(-(d / 0.035) ** 2) * sel
        # up and out and back, the tip moves most (the higher part of the ear)
        high = np.clip((P[:, 1] - ear_y + 0.03) / 0.06, 0, 1)
        P[:, 0] += side * 0.035 * w * high
        P[:, 1] += 0.055 * w * high ** 1.5
        P[:, 2] += 0.02 * w * high
    g.write_back(acc, P)


def add_extras(base, pic, opts):
    kinds = parse(opts.get("prompt", ""))
    surf = hairgen.Surfaces(base)
    color = pic.colors.get("hair") or [120, 90, 70]
    done = []
    if kinds["ears"]:
        add_animal_ears(base, surf, color, kinds["animal"])
        done.append("ears")
    if kinds["tail"]:
        add_tail(base, surf, color, kinds.get("animal", "cat"))
        done.append("tail")
    if kinds["elf"]:
        add_elf_ears(base, surf)
        done.append("elf ears")
    return done
