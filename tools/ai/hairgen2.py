# SPDX-License-Identifier: GPL-3.0-or-later
# Hair, second version: a scalp cap that follows the real head up to a hairline, a curtain of hair that follows the head and then the back and the
# shoulders (pointed locks cut by transparency, chains of spring bones so it sways), and a fringe over the forehead. The colour, the length and the
# fullness come from the picture and the words.
import re

import cv2
import numpy as np

import extrasgen
import hairgen as hg


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def hairline_y(phi, eye_y, neck_y):
    """The height of the edge of the scalp cap at an angle round the head (0 is the front, pi the back)."""
    a = np.abs(phi)
    xs = np.array([0.0, np.radians(50), np.radians(80), np.radians(110), np.pi])
    ys = np.array([eye_y + 0.085, eye_y + 0.078, eye_y + 0.05, eye_y - 0.005, neck_y + 0.05])
    return np.interp(a, xs, ys)


def cap_texture(color, size=(1024, 1024)):
    """The scalp: strands run down from the crown, a light ring round the head and a darker crown."""
    w, h = size
    c = np.array(color[::-1], np.float32)
    v = np.linspace(0, 1, h)[:, None]
    u = np.linspace(0, 1, w)[None, :]
    base = 0.78 + 0.25 * np.exp(-((v - 0.42) / 0.07) ** 2) + 0.08 * v
    streak = 1 + 0.07 * np.sin(u * np.pi * 120 + v * 5) + 0.05 * np.sin(u * np.pi * 47) + 0.03 * np.sin(u * np.pi * 263 + v * 11)
    img = c[None, None, :] * (base * streak)[:, :, None]
    return np.dstack([np.clip(img, 0, 255).astype(np.uint8), np.full((h, w), 255, np.uint8)])


N_VARIANTS = 8
VAR_W, VAR_H = 512, 1024


def lock_atlas(color, seed=7):
    """The textures of single locks side by side (N_VARIANTS of them, each VAR_W wide): a dark root, a wavy light band near the top, flowing streaks,
    a few bright strands, soft dark edges, and a pointed end that is cut by transparency. The ends differ (one point, two points, three, a thin
    lock), and so do the light and the streaks, so the hair does not look like one pattern repeated. Every strip of hair maps one whole lock."""
    rng = np.random.default_rng(seed)
    c = np.array(color[::-1], np.float32)
    w, h = VAR_W, VAR_H
    v = np.linspace(0, 1, h)[:, None]
    u = np.linspace(0, 1, w)[None, :]
    out = np.zeros((h, w * N_VARIANTS, 4), np.uint8)
    tone = [0.86, 1.0, 1.12, 0.94, 1.06, 0.9, 1.0, 1.1]
    for i in range(N_VARIANTS):
        kind = i % 4
        if kind == 0:  # one point
            hw = np.where(v < 0.6, 0.5, 0.5 * np.clip((1 - v) / 0.4, 0, 1) ** 0.9)
            inside = np.abs(u - 0.5) <= np.broadcast_to(hw, (h, w))
        elif kind == 1:  # two points, one longer
            def lobe(cu, ln, wd):
                return np.abs(u - cu) <= wd * np.where(v < ln - 0.4, 1.0, np.clip((ln - v) / 0.4, 0, 1) ** 0.9)
            inside = lobe(0.27, 0.99, 0.27) | lobe(0.74, 0.82, 0.26)
        elif kind == 2:  # a wide lock with three points
            def lobe3(cu, ln, wd):
                return np.abs(u - cu) <= wd * np.where(v < ln - 0.35, 1.0, np.clip((ln - v) / 0.35, 0, 1) ** 0.9)
            inside = lobe3(0.17, 0.78, 0.17) | lobe3(0.5, 0.99, 0.17) | lobe3(0.83, 0.86, 0.17)
        else:  # a thin lock
            hw = np.where(v < 0.78, 0.30, 0.30 * np.clip((1 - v) / 0.22, 0, 1) ** 0.8)
            inside = np.abs(u - 0.5) <= np.broadcast_to(hw, (h, w))
        wob = 0.025 * np.sin(u * 9 + i)
        base = 0.66 + 0.40 * np.clip(v * 1.7, 0, 1) - 0.10 * np.clip((v - 0.85) / 0.15, 0, 1)
        band = 0.40 * np.exp(-((v - (0.17 + wob)) / 0.045) ** 2)
        uu = u + 0.020 * np.sin(v * 8.0 + i * 1.7) + 0.010 * np.sin(v * 19.0 + u * 5)
        streak = 1 + 0.10 * np.sin(uu * np.pi * 2 * (9 + i % 3)) + 0.05 * np.sin(uu * np.pi * 2 * 31 + i)
        bright = np.zeros((1, w), np.float32)
        for bc in rng.random(5):
            bright += np.exp(-((u - bc) / 0.012) ** 2)
        streak = streak + 0.28 * np.clip(bright, 0, 1) * (0.4 + 0.6 * np.sin(v * 5 + i) ** 2)
        edge = np.clip(np.minimum(u, 1 - u) / 0.12, 0, 1)
        shade = (base + band) * streak * (0.78 + 0.22 * edge) * tone[i]
        img = np.clip(c[None, None, :] * shade[:, :, None], 0, 255)
        alpha = cv2.GaussianBlur(inside.astype(np.float32), (0, 0), 1.2)
        alpha = np.where(alpha > 0.5, 255, 0).astype(np.uint8)
        out[:, i * w:(i + 1) * w, :3] = img.astype(np.uint8)
        out[:, i * w:(i + 1) * w, 3] = alpha
    return out


def variant_u(i):
    """The two u values (left and right) of a lock variant, with a hair of margin so the next one does not bleed in."""
    return (i / N_VARIANTS + 0.0015, (i + 1) / N_VARIANTS - 0.0015)


def style_cap(base, color):
    """The cap of the plain VRoid body (the back of the skull is this mesh) is kept: its picture is repainted in the hair colour with a darker crown,
    a light ring round the head and streaks that run down; the spiky outline of the original picture (its see-through part) stays."""
    g, d = base.g, base.g.doc
    props = d["extensions"]["VRM"]["materialProperties"]
    mp = next((m for m in props if "HairBack" in m.get("name", "")), None)
    if mp is None:
        return False
    src = d["textures"][mp["textureProperties"]["_MainTex"]]["source"]
    old = cv2.imdecode(np.frombuffer(g.image_bytes(src), np.uint8), cv2.IMREAD_UNCHANGED)
    if old is None or old.ndim < 3 or old.shape[2] < 4:
        return False
    h, w = old.shape[:2]
    alpha = old[:, :, 3]
    ys, xs = np.where(alpha > 128)
    y0, y1 = ys.min(), ys.max()
    v = ((np.arange(h) - y0) / max(y1 - y0, 1))[:, None]
    u = np.linspace(0, 1, w)[None, :]
    c = np.array(color[::-1], np.float32)
    shade = 0.80 + 0.22 * np.clip(v * 1.6, 0, 1) - 0.12 * np.clip((v - 0.8) / 0.2, 0, 1) + 0.34 * np.exp(-((v - 0.36) / 0.05) ** 2)
    streak = 1 + 0.07 * np.sin(u * np.pi * 2 * 70 + v * 6) + 0.05 * np.sin(u * np.pi * 2 * 23 + v * 2) + 0.03 * np.sin(u * np.pi * 2 * 160)
    img = np.clip(c[None, None, :] * (shade * streak)[:, :, None], 0, 255).astype(np.uint8)
    rgba = np.dstack([img, alpha])
    ok, buf = cv2.imencode(".png", rgba)
    g.replace_image(src, buf.tobytes())
    mp["vectorProperties"]["_EmissionColor"] = [0, 0, 0, 1]
    mp["vectorProperties"]["_ShadeColor"] = [0.6, 0.58, 0.68, 1]
    mp["floatProperties"]["_OutlineWidthMode"] = 1
    mp["floatProperties"]["_OutlineWidth"] = 0.05
    mp["floatProperties"]["_OutlineColorMode"] = 1
    mp["vectorProperties"]["_OutlineColor"] = [0.27, 0.09, 0.13, 1]
    return True


def cap_edge(base, surf):
    """The height of the lower edge of the base hair cap at every angle round the head (0 front, pi back): the rest of the hair starts under it."""
    g, d = base.g, base.g.doc
    prim = next(p for p in d["meshes"][1]["primitives"] if d["materials"][p["material"]]["name"].startswith("N00_000_00_HairBack"))
    P = g.read(prim["attributes"]["POSITION"]).astype(np.float64)
    used = np.unique(g.read(prim["indices"]).astype(np.int64))
    P = P[used]
    rel = P - surf.c
    phi = np.degrees(np.arctan2(rel[:, 0], -rel[:, 2]))
    bins = np.arange(-180, 181, 15)
    ys = np.full(len(bins), np.nan)
    for i, b in enumerate(bins):
        m = np.abs(((phi - b + 180) % 360) - 180) < 9
        if m.any():
            ys[i] = P[m, 1].min()
    ok = ~np.isnan(ys)
    if not ok.any():
        return lambda a: float(surf.c[1])
    ys = np.interp(bins, bins[ok], ys[ok])
    pos = bins >= 0
    xs, vals = bins[pos].astype(float), ys[pos]
    return lambda a: float(np.interp(abs(np.degrees(a)), xs, vals))


def puff_layer(base, rgba):
    """A second cap a little above the first (more at the top of the head): the hair has volume, not a skin of paint on the skull."""
    g, d = base.g, base.g.doc
    prim = next(p for p in d["meshes"][1]["primitives"] if d["materials"][p["material"]]["name"].startswith("N00_000_00_HairBack"))
    P = g.read(prim["attributes"]["POSITION"]).astype(np.float64)
    N = g.read(prim["attributes"]["NORMAL"]).astype(np.float64)
    UVs = g.read(prim["attributes"]["TEXCOORD_0"]).astype(np.float64)
    JO = g.read(prim["attributes"]["JOINTS_0"]).astype(np.int64)
    WE = g.read(prim["attributes"]["WEIGHTS_0"]).astype(np.float64)
    T = g.read(prim["indices"]).reshape(-1, 3).astype(np.int64)
    used = np.unique(T)
    remap = -np.ones(len(P), np.int64)
    remap[used] = np.arange(len(used))
    top = float(P[used, 1].max())
    low = float(P[used, 1].min())
    up = np.clip((P[used, 1] - low) / max(top - low, 1e-3), 0, 1)
    lift = 0.012 + 0.024 * up ** 1.5  # up to about three centimetres at the crown
    V = P[used] + N[used] * lift[:, None]
    joint_nodes = d["skins"][1]["joints"]
    JN = np.vectorize(lambda j: joint_nodes[int(j)])(JO[used])
    import extrasgen
    extrasgen.emit(base, "HairPuff", V, N[used], UVs[used], JN, WE[used], remap[T], rgba, [], cull=False)


def add_hair(base, pic, prm, opts):
    g, d = base.g, base.g.doc
    surf = hg.Surfaces(base)
    rng = np.random.default_rng(int(opts.get("seed", 1)))
    H = float(surf.top)
    hm = hg.measure_hair(pic, surf, H)
    text0 = (opts.get("prompt") or "").lower()
    words = None
    for pattern, ln in ((r"(very long|extra long|floor.?length|hip.?length|ankle)", 0.85), (r"(waist.?length|back.?length)", 0.62), (r"\blong\b", 0.55), (r"(medium|shoulder.?length|mid.?length)", 0.22), (r"(short|bob|pixie|cropped|boyish)", 0.03)):
        if re.search(pattern, text0):
            words = ln
            break
    measured = hm["length"]
    # the words win when there are any; otherwise the picture (and never a bald-looking nothing for a character that plainly has hair)
    length = float(np.clip(opts.get("hair_length", words if words is not None else max(measured, 0.18)), 0.0, 1.1))
    full = float(np.clip(opts.get("hair_fullness", hm["fullness"]), 0.6, 1.8))
    color = pic.colors.get("hair") or [90, 70, 60]
    text = (opts.get("prompt") or "").lower()
    wave_amp = 0.020 if any(w in text for w in ("wavy", "curly", "curls", "waves")) else (0.004 if "straight" in text else 0.010)
    bangs = not any(w in text for w in ("no bangs", "no fringe", "forehead", "slicked", "ponytail"))
    eye_y = float(base.pos("leftEye")[1])
    c, top = surf.c, surf.top
    rx, rz = (surf.hmax[0] - surf.hmin[0]) / 2, (surf.hmax[2] - surf.hmin[2]) / 2
    chin_y = surf.chin_y
    head_i = base.human["head"]
    W0 = g.world_positions()

    style_cap(base, color)
    edge = cap_edge(base, surf)

    # ----- hair from the crown: every strip starts at the top of the head, follows the skull over the top and down (the bangs end at the brows, the
    # strips beside the face frame it, the sides drape back behind the ear and shoulder, the back falls long), so the whole head is covered.
    def ellipse_axes(y, phi, extra):
        t = np.clip((min(max(y, chin_y), top) - c[1]) / max(top - c[1], 1e-3), -1, 1)
        e = np.sqrt(max(1 - t * t, 0.12))
        ha, hb = (rx + 0.013 + extra) * e, (rz + 0.013 + extra) * e
        if y >= chin_y:
            return ha, hb
        ex, zf, zb = surf.torso_at(y)
        back = np.cos(phi) < 0
        a_body = max(ex + 0.022 + extra, ha * 0.9)
        b_body = (zb - c[2] + 0.02 + extra) if back else (c[2] - zf + 0.02 + extra)
        b_body = max(b_body, hb * 0.8)
        k = smooth(chin_y, chin_y - 0.10, y)
        return ha + (a_body - ha) * k, hb + (b_body - hb) * k

    K = 14
    atlas = lock_atlas(color)
    ry_head = top - c[1]

    def strip_points(phi, y_end, extra, wave, phase, drift):
        ax_x, ax_z, ax_y = rx + 0.013 + extra, rz + 0.013 + extra, ry_head + 0.012 + extra
        sp, cp = np.sin(phi), np.cos(phi)
        on_skull = y_end >= c[1]  # a short strip (the bangs) never leaves the skull
        theta_max = float(np.arccos(np.clip((y_end - c[1]) / ax_y, -1, 1))) if on_skull else np.pi / 2
        n_arc = K if on_skull else 6
        pts = np.zeros((K + 1, 3))
        for k in range(K + 1):
            if k <= n_arc:
                th = theta_max * k / n_arc
                pts[k] = [c[0] + ax_x * np.sin(th) * sp, c[1] + ax_y * np.cos(th), c[2] - ax_z * np.sin(th) * cp]
            else:
                s_ = (k - n_arc) / (K - n_arc)
                y = c[1] + (y_end - c[1]) * s_
                ph = phi + drift * s_ ** 1.2
                ha, hb = ellipse_axes(y, ph, extra)
                lat = wave * np.sin(2 * np.pi * (1.7 * s_ + phase)) * min(2.2 * s_, 1.0) if y < chin_y else 0.0
                pts[k] = [c[0] + np.sin(ph) * ha + np.cos(ph) * lat, y, c[2] - np.cos(ph) * hb + np.sin(ph) * lat]
        return pts

    short = length <= 0.02
    y_bang_base = (eye_y + 0.05) if bangs else (c[1] + 0.03)
    y_frame = (chin_y + 0.02) if short else chin_y - 0.04 - min(length, 0.25) * 0.55
    V, Nn, UV, JN, WT, T, new_nodes = [], [], [], [], [], [], []
    chains = []
    layer_cfg = [(0.0, 1.0, (0, 3, 5, 1)), (0.012, 0.9, (2, 4, 6, 7))]
    n_per_layer = 62
    rows_b = [int(0.55 * K), int(0.78 * K), K - 1]
    for layer, (extra, len_mul, variants) in enumerate(layer_cfg):
        for si in range(n_per_layer):
            phi_c = -np.pi + ((si + 0.5 + 0.3 * (rng.random() - 0.5) + 0.5 * layer) / n_per_layer) * 2 * np.pi
            phi_w = float(np.arctan2(np.sin(phi_c), np.cos(phi_c)))
            a = abs(phi_w)
            side = abs(np.sin(phi_c))
            y_bang = y_bang_base + 0.03 * rng.random()
            lf = (0.62 + 0.38 * (1 - side ** 2.2)) * len_mul * (0.82 + 0.18 * rng.random())
            y_full = (chin_y + 0.02) if short else chin_y - length * lf
            if a < np.radians(20):
                y_end = y_bang
            elif a < np.radians(75):
                y_end = y_bang + (y_frame - y_bang) * smooth(np.radians(20), np.radians(75), a)
            elif a < np.radians(105):
                y_end = y_frame + (y_full - y_frame) * smooth(np.radians(75), np.radians(105), a)
            else:
                y_end = y_full
            y_end = min(y_end, top - 0.04)
            width = 0.022 + 0.010 * rng.random()
            delta = width / (2 * 0.105)
            wave = wave_amp * (0.8 + 0.5 * rng.random())
            phase = rng.random()
            drift = float(np.sign(np.sin(phi_c))) * (np.pi - a) * 0.55 * side ** 1.2 if a >= np.radians(70) else 0.0
            grid = np.zeros((K + 1, 3, 3))
            for ci, dphi in enumerate((-delta, 0.0, delta)):
                grid[:, ci, :] = strip_points(phi_c + dphi, y_end, extra, wave, phase, drift)
            parent, pw, idx = head_i, W0[head_i], []
            for r in rows_b:
                ni = g.add_node(f"J_Sec_Hair{layer}_{si}_{len(idx) + 1}", parent, grid[r, 1], pw)
                new_nodes.append(ni)
                parent, pw = ni, grid[r, 1]
                idx.append(ni)
            chains.append(idx)
            var = variants[int(rng.integers(0, len(variants)))]
            u0, u1 = variant_u(var)
            b0 = len(V)
            for k in range(K + 1):
                for ci in range(3):
                    p_ = grid[k, ci]
                    V.append(p_)
                    out = np.array([p_[0] - c[0], p_[1] - c[1] * 0.0 - c[1], p_[2] - c[2]])
                    out[1] = max(out[1], 0.0) * 0.6
                    Nn.append(out / max(np.linalg.norm(out), 1e-6))
                    UV.append([u0 + (u1 - u0) * ci / 2.0, k / K])
                    if k < rows_b[0]:
                        t = k / rows_b[0]
                        JN.append([head_i, idx[0], 0, 0])
                        WT.append([1 - 0.6 * t, 0.6 * t, 0, 0])
                    else:
                        lv = np.interp(k, rows_b, [0, 1, 2])
                        lo = min(int(np.floor(lv)), 2)
                        hi = min(lo + 1, 2)
                        t = lv - lo
                        JN.append([idx[lo], idx[hi], 0, 0])
                        WT.append([1 - t, t, 0, 0])
            for k in range(K):
                for ci in range(2):
                    a_ = b0 + k * 3 + ci
                    b_ = a_ + 1
                    c_ = a_ + 3
                    d_ = c_ + 1
                    T += [[a_, b_, c_], [b_, d_, c_]]
    extrasgen.emit(base, "HairLocks", np.array(V), np.array(Nn), np.array(UV), np.array(JN), np.array(WT), np.array(T), atlas, new_nodes, cull=False)
    hg.add_springs(base, chains, comment="Hair", stiff=0.55, drag=0.4, gravity=0.0, radius=0.015)
    hg.add_head_colliders(base, surf)
    return True
