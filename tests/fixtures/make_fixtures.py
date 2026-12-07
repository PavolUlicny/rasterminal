#!/usr/bin/env python3
"""Writes the generated scene fixtures (tests/scenes/manifest.txt) next to this script.

  make_fixtures.py [--check]

--check regenerates into memory and fails if any committed file differs. Output is byte-stable:
no timestamps, fixed float formatting, fixed JSON key order.
"""

import base64
import json
import math
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent


def f32(values):
    return struct.pack(f"<{len(values)}f", *values)


def u16(values):
    return struct.pack(f"<{len(values)}H", *values)


class Gltf:
    """One embedded buffer; accessors are appended as views of it."""

    def __init__(self):
        self.data = bytearray()
        self.doc = {"asset": {"version": "2.0", "generator": "tests/fixtures/make_fixtures.py"},
                    "scene": 0, "scenes": [{"nodes": []}], "nodes": [], "meshes": [],
                    "materials": [], "accessors": [], "bufferViews": []}

    def accessor(self, raw, component, count, kind, target, bounds=None):
        while len(self.data) % 4:
            self.data.append(0)
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw), "target": target}
        self.data += raw
        self.doc["bufferViews"].append(view)
        acc = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": component,
               "count": count, "type": kind}
        if bounds:
            acc["min"], acc["max"] = bounds
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def primitive(self, positions, normals, indices, material):
        n = len(positions) // 3
        lo = [min(positions[i::3]) for i in range(3)]
        hi = [max(positions[i::3]) for i in range(3)]
        return {
            "attributes": {
                "POSITION": self.accessor(f32(positions), 5126, n, "VEC3", 34962, (lo, hi)),
                "NORMAL": self.accessor(f32(normals), 5126, n, "VEC3", 34962),
            },
            "indices": self.accessor(u16(indices), 5123, len(indices), "SCALAR", 34963),
            "material": material,
        }

    def node(self, node, root=True):
        self.doc["nodes"].append(node)
        index = len(self.doc["nodes"]) - 1
        if root:
            self.doc["scenes"][0]["nodes"].append(index)
        return index

    def encode(self):
        uri = "data:application/octet-stream;base64," + base64.b64encode(bytes(self.data)).decode()
        self.doc["buffers"] = [{"byteLength": len(self.data), "uri": uri}]
        return (json.dumps(self.doc, indent=1) + "\n").encode()


def box(cx, cy, cz, sx, sy, sz, base=0):
    """Axis-aligned box with flat normals: positions, normals, indices."""
    pos, nrm, idx = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            if sign < 0:
                u, v = v, u
            corners = []
            for du, dv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                c = [0.0, 0.0, 0.0]
                c[axis] = sign
                c[u] = du
                c[v] = dv
                corners.append(c)
            first = base + len(pos) // 3
            half = (sx / 2, sy / 2, sz / 2)
            centre = (cx, cy, cz)
            for c in corners:
                pos += [centre[k] + c[k] * half[k] for k in range(3)]
                nrm += [float(sign) if k == axis else 0.0 for k in range(3)]
            idx += [first, first + 1, first + 2, first, first + 2, first + 3]
    return pos, nrm, idx


def uv_sphere(radius, rings, segments):
    pos, nrm, idx = [], [], []
    for r in range(rings + 1):
        theta = math.pi * r / rings
        for s in range(segments + 1):
            phi = 2 * math.pi * s / segments
            n = (math.sin(theta) * math.cos(phi), math.cos(theta), math.sin(theta) * math.sin(phi))
            pos += [radius * c for c in n]
            nrm += list(n)
    for r in range(rings):
        for s in range(segments):
            a = r * (segments + 1) + s
            b = a + segments + 1
            # The pole rings collapse to a point, so each keeps only its non-degenerate triangle.
            if r > 0:
                idx += [a, a + 1, b]
            if r < rings - 1:
                idx += [a + 1, b + 1, b]
    return pos, nrm, idx


def blend_stack():
    """64 overlapping blended quads, eight to a material, stacked 1/64 apart in depth.

    Each quad shifts along a spiral so the view through the centre crosses every layer while the
    edges show shallower stacks. glTF has no additive or multiply mode, so every quad is BLEND.
    """
    g = Gltf()
    colors = [(0.9, 0.2, 0.2), (0.2, 0.9, 0.2), (0.2, 0.3, 0.9), (0.9, 0.9, 0.2),
              (0.9, 0.2, 0.9), (0.2, 0.9, 0.9), (0.95, 0.6, 0.2), (0.6, 0.6, 0.6)]
    for i, (r, gr, b) in enumerate(colors):
        g.doc["materials"].append({
            "name": f"layer{i}",
            "pbrMetallicRoughness": {"baseColorFactor": [r, gr, b, 0.15 + 0.05 * i],
                                     "metallicFactor": 0.0, "roughnessFactor": 0.6},
            "alphaMode": "BLEND", "doubleSided": True})
    prims = []
    for m in range(8):
        pos, nrm, idx = [], [], []
        for k in range(8):
            layer = m + 8 * k
            angle = layer * 2.39996
            ox, oy = 0.15 * math.cos(angle), 0.15 * math.sin(angle)
            z = layer / 64 - 0.5
            first = len(pos) // 3
            for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                pos += [ox + dx, oy + dy, z]
                nrm += [0.0, 0.0, 1.0]
            idx += [first, first + 1, first + 2, first, first + 2, first + 3]
        prims.append(g.primitive(pos, nrm, idx, m))
    g.doc["meshes"].append({"name": "stack", "primitives": prims})
    g.node({"name": "stack", "mesh": 0})
    return g.encode()


def points_ply():
    """2000 colored points on a Fibonacci sphere, with no faces."""
    n = 2000
    lines = ["ply", "format ascii 1.0", f"element vertex {n}", "property float x",
             "property float y", "property float z", "property uchar red", "property uchar green",
             "property uchar blue", "end_header"]
    golden = math.pi * (3 - math.sqrt(5))
    for i in range(n):
        y = 1 - 2 * (i + 0.5) / n
        r = math.sqrt(1 - y * y)
        x, z = r * math.cos(golden * i), r * math.sin(golden * i)
        color = [round(255 * (c * 0.5 + 0.5)) for c in (x, y, z)]
        lines.append(f"{x:.6f} {y:.6f} {z:.6f} {color[0]} {color[1]} {color[2]}")
    return ("\n".join(lines) + "\n").encode()


def z_up_stl():
    """A house in Z-up coordinates: a box, a gabled roof along +Z and a chimney at +X.

    Facet normals are zero so the loader derives them from the winding.
    """
    tris = []
    pos, _, idx = box(0, 0, 0.5, 2, 1.4, 1)
    for i in range(0, len(idx), 3):
        tris.append([tuple(pos[3 * idx[i + k]:3 * idx[i + k] + 3]) for k in range(3)])
    # Roof: ridge along X at z = 1.6, eaves at z = 1 on y = +-0.7.
    a, b, c, d = (-1, -0.7, 1), (1, -0.7, 1), (1, 0.7, 1), (-1, 0.7, 1)
    e, f = (-1, 0, 1.6), (1, 0, 1.6)
    tris += [[a, b, f], [a, f, e], [c, d, e], [c, e, f], [a, e, d], [b, c, f]]
    pos, _, idx = box(0.6, 0.35, 1.5, 0.25, 0.25, 0.8)
    for i in range(0, len(idx), 3):
        tris.append([tuple(pos[3 * idx[i + k]:3 * idx[i + k] + 3]) for k in range(3)])
    out = bytearray(b"z_up house, generated by tests/fixtures/make_fixtures.py".ljust(80, b" "))
    out += struct.pack("<I", len(tris))
    for t in tris:
        out += f32([0.0, 0.0, 0.0] + [c for v in t for c in v])
        out += struct.pack("<H", 0)
    return bytes(out)


def png_rgba(width, height, pixels):
    """pixels: rows of (r, g, b, a) bytes."""
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in pixels)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(raw, 9))
            + chunk(b"IEND", b""))


# Cube face directions in glTF/KTX order: +X, -X, +Y, -Y, +Z, -Z; (forward, right, down) axes.
FACES = [((1, 0, 0), (0, 0, -1), (0, -1, 0)), ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
         ((0, 1, 0), (1, 0, 0), (0, 0, 1)), ((0, -1, 0), (1, 0, 0), (0, 0, -1)),
         ((0, 0, 1), (1, 0, 0), (0, -1, 0)), ((0, 0, -1), (-1, 0, 0), (0, -1, 0))]


def sky(d):
    """Linear radiance: sky gradient, warm ground, a tint per horizontal direction, a sun above 1.0
    so the RGBD encoding stores a divisor below one."""
    x, y, z = d
    up = max(y, 0.0)
    color = [0.25 + 0.2 * up, 0.35 + 0.3 * up, 0.5 + 0.45 * up] if y >= 0 else [0.3, 0.22, 0.15]
    color[0] += 0.15 * max(x, 0.0)
    color[2] += 0.15 * max(z, 0.0)
    sun = (0.3, 0.9, 0.3)
    s = sum(a * b for a, b in zip(d, sun)) / math.sqrt(sum(a * a for a in sun))
    if s > 0.97:
        color = [c + 6.0 for c in color]
    return color


def rgbd(color):
    m = max(color)
    a = 1.0 if m <= 1.0 else 1.0 / m
    return tuple(round(255 * min(1.0, c * a)) for c in color) + (round(255 * a),)


def face_png(face, size):
    fwd, right, down = FACES[face]
    rows = []
    for j in range(size):
        row = []
        for i in range(size):
            u, v = (2 * (i + 0.5) / size - 1), (2 * (j + 0.5) / size - 1)
            d = [fwd[k] + u * right[k] + v * down[k] for k in range(3)]
            n = math.sqrt(sum(c * c for c in d))
            row.append(rgbd(sky([c / n for c in d])))
        rows.append(row)
    return png_rgba(size, size, rows)


def sh9(fn, samples=64):
    """SH projection of fn over the sphere, in the order L00, L1-1, L10, L11, L2-2 .. L22."""
    coeffs = [[0.0, 0.0, 0.0] for _ in range(9)]
    weight = 4 * math.pi / (samples * 2 * samples)
    for a in range(samples):
        y = 1 - 2 * (a + 0.5) / samples
        r = math.sqrt(1 - y * y)
        for b in range(2 * samples):
            phi = 2 * math.pi * (b + 0.5) / (2 * samples)
            x, z = r * math.cos(phi), r * math.sin(phi)
            basis = [0.282095, 0.488603 * y, 0.488603 * z, 0.488603 * x, 1.092548 * x * y,
                     1.092548 * y * z, 0.315392 * (3 * z * z - 1), 1.092548 * x * z,
                     0.546274 * (x * x - y * y)]
            c = fn((x, y, z))
            for k in range(9):
                for ch in range(3):
                    coeffs[k][ch] += basis[k] * c[ch] * weight
    return [[round(v, 6) for v in row] for row in coeffs]


def ibl():
    """Three spheres under a stored environment (EXT_lights_image_based), 8 px faces, four levels.

    The irradiance coefficients are the SH projection of the same radiance the faces store.
    """
    g = Gltf()
    for name, metal, rough in (("mirror", 1.0, 0.05), ("brushed", 1.0, 0.5), ("plastic", 0.0, 0.4)):
        g.doc["materials"].append({"name": name, "pbrMetallicRoughness": {
            "baseColorFactor": [0.9, 0.9, 0.9, 1.0], "metallicFactor": metal,
            "roughnessFactor": rough}})
    pos, nrm, idx = uv_sphere(0.45, 16, 32)
    g.doc["meshes"] = [{"name": f"sphere{m}", "primitives": [g.primitive(pos, nrm, idx, m)]}
                       for m in range(3)]
    for m in range(3):
        g.node({"name": f"sphere{m}", "mesh": m, "translation": [1.1 * (m - 1), 0.0, 0.0]})
    g.doc["images"] = []
    levels = []
    for size in (8, 4, 2, 1):
        level = []
        for face in range(6):
            uri = "data:image/png;base64," + base64.b64encode(face_png(face, size)).decode()
            g.doc["images"].append({"uri": uri})
            level.append(len(g.doc["images"]) - 1)
        levels.append(level)
    g.doc["extensionsUsed"] = ["EXT_lights_image_based"]
    g.doc["extensions"] = {"EXT_lights_image_based": {"lights": [{
        "name": "sky", "intensity": 1.0, "rotation": [0.0, 0.0, 0.0, 1.0],
        "irradianceCoefficients": sh9(sky), "specularImageSize": 8, "specularImages": levels}]}}
    g.doc["scenes"][0]["extensions"] = {"EXT_lights_image_based": {"light": 0}}
    return g.encode()


def spot_wide():
    """A spot with a 75 degree outer cone over a floor and four boxes, all casting shadows.

    The cone is wider than one shadow map frustum covers, so the renderer needs the cube map.
    """
    g = Gltf()
    g.doc["materials"] = [
        {"name": "floor", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.8, 0.8, 1.0],
                                                   "metallicFactor": 0.0, "roughnessFactor": 0.9}},
        {"name": "box", "pbrMetallicRoughness": {"baseColorFactor": [0.8, 0.3, 0.2, 1.0],
                                                 "metallicFactor": 0.0, "roughnessFactor": 0.5}}]
    floor = ([-5.0, 0.0, -5.0, 5.0, 0.0, -5.0, 5.0, 0.0, 5.0, -5.0, 0.0, 5.0], [0.0, 1.0, 0.0] * 4,
             [0, 2, 1, 0, 3, 2])
    g.doc["meshes"].append({"name": "floor", "primitives": [g.primitive(*floor, 0)]})
    pos, nrm, idx = [], [], []
    for cx, cz in ((-2.5, 0.0), (2.5, 0.0), (0.0, -2.5), (0.0, 2.5)):
        p, n, i = box(cx, 0.5, cz, 0.6, 1.0, 0.6, len(pos) // 3)
        pos, nrm, idx = pos + p, nrm + n, idx + i
    g.doc["meshes"].append({"name": "boxes", "primitives": [g.primitive(pos, nrm, idx, 1)]})
    g.node({"name": "floor", "mesh": 0})
    g.node({"name": "boxes", "mesh": 1})
    g.doc["extensionsUsed"] = ["KHR_lights_punctual"]
    g.doc["extensions"] = {"KHR_lights_punctual": {"lights": [{
        "name": "wide", "type": "spot", "color": [1.0, 0.95, 0.85], "intensity": 40.0,
        "spot": {"innerConeAngle": round(math.radians(60), 6),
                 "outerConeAngle": round(math.radians(75), 6)}}]}}
    # The spot points down its local -Z; rotate -90 degrees about X to aim at the floor.
    s = round(math.sqrt(0.5), 6)
    g.node({"name": "spot", "translation": [0.0, 2.0, 0.0], "rotation": [-s, 0.0, 0.0, s],
            "extensions": {"KHR_lights_punctual": {"light": 0}}})
    return g.encode()


FIXTURES = {
    "blend_stack.gltf": blend_stack,
    "points.ply": points_ply,
    "z_up.stl": z_up_stl,
    "ibl.gltf": ibl,
    "spot_wide.gltf": spot_wide,
}


def main(argv):
    check = argv[1:] == ["--check"]
    if argv[1:] and not check:
        print(__doc__.strip().splitlines()[2].strip())
        return 2
    stale = []
    for name, make in FIXTURES.items():
        data = make()
        path = HERE / name
        if check:
            if not path.exists() or path.read_bytes() != data:
                stale.append(name)
        else:
            path.write_bytes(data)
    for name in stale:
        print(f"{name} differs from its generator; run tests/fixtures/make_fixtures.py")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
