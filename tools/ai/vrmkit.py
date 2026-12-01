# SPDX-License-Identifier: GPL-3.0-or-later
# Reading, editing and writing VRM 0.x / glTF binary files with numpy: accessors, nodes, skins, materials, spring bones.
# Used by `generate.py` to turn a picture of a character into a custom body, hair and clothes on a plain VRoid body.
import json
import struct

import numpy as np

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


class Glb:
    def __init__(self, data):
        if data[:4] != b"glTF":
            raise ValueError("not a GLB file")
        pos = 12
        self.doc, self.bin = None, bytearray()
        while pos < len(data):
            n, kind = struct.unpack("<II", data[pos:pos + 8])
            chunk = data[pos + 8:pos + 8 + n]
            if kind == 0x4E4F534A:
                self.doc = json.loads(chunk)
            elif kind == 0x004E4942:
                self.bin = bytearray(chunk)
            pos += 8 + n

    # ------------------------------------------------------------- accessors
    def read(self, acc):
        a = self.doc["accessors"][acc]
        v = self.doc["bufferViews"][a["bufferView"]]
        dt = np.dtype(COMP[a["componentType"]])
        n = NCOMP[a["type"]]
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride")
        if stride and stride != dt.itemsize * n:
            raw = np.frombuffer(self.bin, np.uint8, count=stride * a["count"], offset=start).reshape(a["count"], stride)
            out = raw[:, :dt.itemsize * n].copy().view(dt).reshape(a["count"], n)
        else:
            out = np.frombuffer(self.bin, dt, count=a["count"] * n, offset=start).reshape(a["count"], n).copy()
        return out if n > 1 else out[:, 0]

    def write_back(self, acc, arr):
        """Overwrite an accessor's numbers in place (same count and type)."""
        a = self.doc["accessors"][acc]
        v = self.doc["bufferViews"][a["bufferView"]]
        dt = np.dtype(COMP[a["componentType"]])
        n = NCOMP[a["type"]]
        arr = np.ascontiguousarray(arr, dtype=dt).reshape(a["count"], n)
        start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = v.get("byteStride")
        if stride and stride != dt.itemsize * n:
            for i in range(a["count"]):
                self.bin[start + i * stride:start + i * stride + dt.itemsize * n] = arr[i].tobytes()
        else:
            self.bin[start:start + arr.nbytes] = arr.tobytes()
        if a["type"] == "VEC3" and a["componentType"] == 5126:
            a["min"] = [float(x) for x in arr.min(axis=0)]
            a["max"] = [float(x) for x in arr.max(axis=0)]

    def add_view(self, data, target=None):
        pad = -len(self.bin) % 4
        self.bin += b"\0" * pad
        off = len(self.bin)
        self.bin += data
        v = {"buffer": 0, "byteOffset": off, "byteLength": len(data)}
        if target:
            v["target"] = target
        self.doc["bufferViews"].append(v)
        return len(self.doc["bufferViews"]) - 1

    def add_accessor(self, arr, kind, comp=5126, target=None, bounds=False):
        arr = np.ascontiguousarray(arr, dtype=COMP[comp])
        n = NCOMP[kind]
        count = arr.shape[0] if n > 1 or arr.ndim > 1 else arr.shape[0]
        view = self.add_view(arr.tobytes(), target)
        a = {"bufferView": view, "componentType": comp, "count": int(count), "type": kind}
        if bounds:
            a["min"] = [float(x) for x in arr.reshape(count, n).min(axis=0)]
            a["max"] = [float(x) for x in arr.reshape(count, n).max(axis=0)]
        self.doc["accessors"].append(a)
        return len(self.doc["accessors"]) - 1

    # ------------------------------------------------------------- images and textures
    def image_bytes(self, i):
        v = self.doc["bufferViews"][self.doc["images"][i]["bufferView"]]
        o = v.get("byteOffset", 0)
        return bytes(self.bin[o:o + v["byteLength"]])

    def add_texture(self, png, name="generated"):
        view = self.add_view(png)
        self.doc["images"].append({"bufferView": view, "mimeType": "image/png", "name": name})
        self.doc["textures"].append({"source": len(self.doc["images"]) - 1, "sampler": 0} if self.doc.get("samplers") else {"source": len(self.doc["images"]) - 1})
        return len(self.doc["textures"]) - 1

    def replace_image(self, i, png):
        """Give an image new PNG bytes (a new buffer view; the old bytes stay unused and are dropped by compact())."""
        self.doc["images"][i]["bufferView"] = self.add_view(png)

    # ------------------------------------------------------------- nodes
    def parents(self):
        par = [None] * len(self.doc["nodes"])
        for i, n in enumerate(self.doc["nodes"]):
            for c in n.get("children", []):
                par[c] = i
        return par

    def world_positions(self):
        nodes, par = self.doc["nodes"], self.parents()
        w = [None] * len(nodes)

        def go(i):
            if w[i] is None:
                t = np.array(nodes[i].get("translation", [0, 0, 0]), np.float64)
                w[i] = t if par[i] is None else go(par[i]) + t
            return w[i]

        for i in range(len(nodes)):
            go(i)
        return np.array(w)

    def set_world_positions(self, pos):
        """Set every node's translation so that its world position is `pos` (rotations are identity in VRM files)."""
        par = self.parents()
        for i, n in enumerate(self.doc["nodes"]):
            t = pos[i] if par[i] is None else pos[i] - pos[par[i]]
            n["translation"] = [float(x) for x in t]

    def add_node(self, name, parent, world_pos, parent_world):
        n = {"name": name, "translation": [float(x) for x in (np.array(world_pos) - np.array(parent_world))], "rotation": [0, 0, 0, 1], "scale": [1, 1, 1]}
        self.doc["nodes"].append(n)
        idx = len(self.doc["nodes"]) - 1
        self.doc["nodes"][parent].setdefault("children", []).append(idx)
        return idx

    # ------------------------------------------------------------- output
    def compact_and_pack(self):
        """Keep only the buffer views that something points to, then write the GLB."""
        doc = self.doc
        used = set()
        for a in doc["accessors"]:
            if "bufferView" in a:
                used.add(a["bufferView"])
        for im in doc["images"]:
            if "bufferView" in im:
                used.add(im["bufferView"])
        order = sorted(used)
        remap, out, views = {}, bytearray(), []
        for k in order:
            v = doc["bufferViews"][k]
            o = v.get("byteOffset", 0)
            data = bytes(self.bin[o:o + v["byteLength"]])
            out += b"\0" * (-len(out) % 4)
            nv = {kk: vv for kk, vv in v.items() if kk != "byteOffset"}
            nv["byteOffset"] = len(out)
            remap[k] = len(views)
            views.append(nv)
            out += data
        for a in doc["accessors"]:
            if "bufferView" in a:
                a["bufferView"] = remap[a["bufferView"]]
        for im in doc["images"]:
            if "bufferView" in im:
                im["bufferView"] = remap[im["bufferView"]]
        doc["bufferViews"] = views
        doc["buffers"][0]["byteLength"] = len(out)
        js = json.dumps(doc, separators=(",", ":")).encode()
        js += b" " * (-len(js) % 4)
        out += b"\0" * (-len(out) % 4)
        total = 12 + 8 + len(js) + 8 + len(out)
        return b"glTF" + struct.pack("<II", 2, total) + struct.pack("<II", len(js), 0x4E4F534A) + js + struct.pack("<II", len(out), 0x004E4942) + bytes(out)
