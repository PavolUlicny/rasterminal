"""Writes the generated fixtures (tests/scenes/manifest.txt, additive/) next to this script.

  make_fixtures.py [--check]

--check regenerates into memory and fails if any committed file differs. Output is byte-stable:
no timestamps, fixed float formatting, fixed JSON key order, and PNGs stored without compression,
whose bytes would depend on the zlib that Python uses.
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
        view = {"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)}
        if target:
            view["target"] = target
        self.data += raw
        self.doc["bufferViews"].append(view)
        acc = {"bufferView": len(self.doc["bufferViews"]) - 1, "componentType": component,
               "count": count, "type": kind}
        if bounds:
            acc["min"], acc["max"] = bounds
        self.doc["accessors"].append(acc)
        return len(self.doc["accessors"]) - 1

    def primitive(self, positions, normals, indices, material, uvs=None):
        n = len(positions) // 3
        lo = [min(positions[i::3]) for i in range(3)]
        hi = [max(positions[i::3]) for i in range(3)]
        attributes = {
            "POSITION": self.accessor(f32(positions), 5126, n, "VEC3", 34962, (lo, hi)),
            "NORMAL": self.accessor(f32(normals), 5126, n, "VEC3", 34962),
        }
        if uvs is not None:
            attributes["TEXCOORD_0"] = self.accessor(f32(uvs), 5126, n, "VEC2", 34962)
        return {
            "attributes": attributes,
            "indices": self.accessor(u16(indices), 5123, len(indices), "SCALAR", 34963),
            "material": material,
        }

    def material(self, name, color=(1.0, 1.0, 1.0, 1.0), metallic=0.0, roughness=0.0, extensions=None, **rest):
        m = {"name": name, "pbrMetallicRoughness": {"baseColorFactor": list(color), "metallicFactor": metallic,
                                                    "roughnessFactor": roughness}}
        if extensions:
            m["extensions"] = extensions
        m.update(rest)
        self.doc["materials"].append(m)
        return len(self.doc["materials"]) - 1

    def mesh(self, name, prims):
        self.doc["meshes"].append({"name": name, "primitives": prims})
        self.node({"name": name, "mesh": len(self.doc["meshes"]) - 1})

    def flat(self, q, material):
        pos, nrm, idx, uvs = q
        return self.primitive(pos, nrm, idx, material, uvs)

    def png_texture(self, png):
        """An embedded PNG image, sampled nearest so its texels stay sharp."""
        doc = self.doc
        doc.setdefault("images", []).append(
            {"uri": "data:image/png;base64," + base64.b64encode(png).decode()})
        doc.setdefault("samplers", [{"magFilter": 9728, "minFilter": 9728}])
        doc.setdefault("textures", []).append({"source": len(doc["images"]) - 1, "sampler": 0})
        return len(doc["textures"]) - 1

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


def zlib_stored(data):
    """`data` as a zlib stream of stored blocks. zlib's own level 0 splits them as it likes."""
    out = bytearray(b"\x78\x01")
    for start in range(0, len(data), 0xFFFF):
        block = data[start:start + 0xFFFF]
        out += struct.pack("<BHH", start + len(block) == len(data), len(block), len(block) ^ 0xFFFF) + block
    return bytes(out) + struct.pack(">I", zlib.adler32(data))


def png_rgba(width, height, pixels):
    """pixels: rows of (r, g, b, a) bytes."""
    raw = b"".join(b"\x00" + bytes(c for px in row for c in px) for row in pixels)

    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib_stored(raw))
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
    s = sum(a * b for a, b in zip(d, sun, strict=True)) / math.sqrt(sum(a * a for a in sun))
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


def quad(cx, cy, cz, w, h):
    """A quad facing +Z: positions, normals, indices, UVs."""
    pos, uvs = [], []
    for dx, dy in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
        pos += [cx + dx * w, cy + dy * h, cz]
        uvs += [dx + 0.5, 0.5 - dy]
    return pos, [0.0, 0.0, 1.0] * 4, [0, 1, 2, 0, 2, 3], uvs


def transmission():
    """Glass cases in a 3 by 3 grid in front of a checkered wall, lit by a point light behind them.

    Rows from the top: thin smooth, thin rough, a volume with attenuation; a masked and a blended
    transmissive quad, two glass quads one behind the other; a blend quad behind rough glass, an
    opaque box in front of a refracting slab, and metallic glass. The camera has no far plane.
    """
    g = Gltf()
    checker = [[(230, 230, 230, 255) if (x // 4 + y // 4) % 2 else (40, 40, 40, 255) for x in range(32)]
               for y in range(32)]
    wall_texture = g.png_texture(png_rgba(32, 32, checker))
    holes = [[(255, 255, 255, 0 if (x // 2 + y // 2) % 2 else 255) for x in range(8)] for y in range(8)]
    mask_texture = g.png_texture(png_rgba(8, 8, holes))

    def glass(t=1.0, thickness=None, attenuation=None):
        ext = {"KHR_materials_transmission": {"transmissionFactor": t}}
        if thickness is not None:
            volume = {"thicknessFactor": thickness}
            if attenuation:
                volume["attenuationColor"], volume["attenuationDistance"] = attenuation
            ext["KHR_materials_volume"] = volume
        return ext

    wall = g.material("wall", roughness=0.8, doubleSided=False)
    g.doc["materials"][wall]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": wall_texture}
    cases = [
        ("thin_smooth", g.material("thin_smooth", (0.9, 0.95, 1.0, 1.0), extensions=glass(), doubleSided=True)),
        ("thin_rough", g.material("thin_rough", roughness=0.5, extensions=glass(), doubleSided=True)),
        ("volume", g.material("volume", roughness=0.1, extensions=glass(1.0, 0.6, ([0.9, 0.5, 0.2], 0.4)))),
        ("mask", g.material("mask", extensions=glass(), alphaMode="MASK", alphaCutoff=0.5, doubleSided=True)),
        ("blend", g.material("blend", (0.4, 0.8, 0.4, 0.5), extensions=glass(0.8), alphaMode="BLEND",
                           doubleSided=True)),
        ("pair", g.material("pair", (1.0, 0.85, 0.7, 1.0), roughness=0.2, extensions=glass(), doubleSided=True)),
        ("behind", g.material("behind_rough", roughness=0.6, extensions=glass(), doubleSided=True)),
        ("slab", g.material("slab", extensions=glass(1.0, 0.3))),
        ("metal", g.material("metal", (0.95, 0.8, 0.5, 1.0), metallic=1.0, roughness=0.2, extensions=glass(),
                           doubleSided=True)),
    ]
    g.doc["materials"][cases[3][1]]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": mask_texture}
    tinted = g.material("tinted", (0.9, 0.2, 0.2, 0.6), roughness=0.5, alphaMode="BLEND", doubleSided=True)
    solid = g.material("solid", (0.2, 0.4, 0.9, 1.0), roughness=0.4)

    g.mesh("wall", [g.flat(quad(0.0, 0.0, -2.0, 8.0, 8.0), wall)])
    for i, (name, m) in enumerate(cases):
        cx, cy = (i % 3 - 1) * 2.0, (1 - i // 3) * 2.0
        if name == "volume":
            pos, nrm, idx = uv_sphere(0.7, 12, 24)
            pos = [c + (cx, cy, 0.0)[k % 3] for k, c in enumerate(pos)]
            g.mesh(name, [g.primitive(pos, nrm, idx, m)])
        elif name == "slab":
            g.mesh(name, [g.primitive(*box(cx, cy, 0.0, 1.6, 1.6, 0.3), m),
                        g.primitive(*box(cx + 0.3, cy + 0.3, 0.6, 0.4, 0.4, 0.4), solid)])
        elif name == "pair":
            g.mesh(name, [g.flat(quad(cx - 0.2, cy, 0.4, 1.2, 1.2), m),
                        g.flat(quad(cx + 0.2, cy, -0.4, 1.2, 1.2), m)])
        elif name == "behind":
            g.mesh(name, [g.flat(quad(cx, cy, 0.4, 1.4, 1.4), m),
                        g.flat(quad(cx + 0.3, cy - 0.3, -0.4, 1.0, 1.0), tinted)])
        else:
            g.mesh(name, [g.flat(quad(cx, cy, 0.0, 1.4, 1.4), m)])
    g.doc["extensionsUsed"] = ["KHR_lights_punctual", "KHR_materials_transmission", "KHR_materials_volume"]
    g.doc["extensions"] = {"KHR_lights_punctual": {"lights": [{
        "name": "back", "type": "point", "color": [1.0, 0.95, 0.9], "intensity": 30.0}]}}
    g.node({"name": "light", "translation": [1.0, 1.5, -1.0], "extensions": {"KHR_lights_punctual": {"light": 0}}})
    g.doc["cameras"] = [{"type": "perspective",
                         "perspective": {"yfov": 0.9, "znear": 0.1, "aspectRatio": 1.0}}]
    g.node({"name": "camera", "translation": [0.0, 0.0, 6.0], "camera": 0})
    return g.encode()


def layers():
    """Material layers in a 3 by 3 grid, a row of 4 and two columns of 3 in front of a checkered wall.

    Rows from the top: a coat over a bumpy base, a bumpy coat over a smooth base, a coated blend quad;
    a rough coat over glass, a textured coat over a colored reflectance, colored specular on glass; a
    coated metal, a dielectric without specular and a coated emitter; a bumpy brushed metal, a filmed
    glass, coated velvet, and sheen, film and anisotropy at once. On the left a coated and sheened leaf, a
    coated cup of diffuse transmission and a blended leaf; on the right a coated and filmed prism, glass that also
    transmits diffuse light, and a brushed half metal that does. No mesh has tangents. Two lights stand before
    and behind the materials. The camera has no far plane.
    """
    g = Gltf()
    checker = [[(230, 230, 230, 255) if (x // 4 + y // 4) % 2 else (40, 40, 40, 255) for x in range(32)]
               for y in range(32)]
    wall_texture = g.png_texture(png_rgba(32, 32, checker))
    # Tangent space normals leaning along u and v in turn.
    leans = [(168, 128, 121, 255), (128, 168, 121, 255), (88, 128, 121, 255), (128, 88, 121, 255)]
    bumps = [[leans[(x // 2 + 2 * (y // 2)) % 4] for x in range(16)] for y in range(16)]
    normal = {"index": g.png_texture(png_rgba(16, 16, bumps))}
    # R is a coat's factor and G its roughness; alpha is a specular weight.
    ramps = {"index": g.png_texture(png_rgba(8, 8, [[(255 - 36 * x, 36 * y, 0, 36 * x) for x in range(8)]
                                                    for y in range(8)]))}

    # RG turns the direction by a quarter from one half to the other, and B is an anisotropy's strength.
    turns = {"index": g.png_texture(png_rgba(8, 8, [[(255, 128, 255, 255) if x < 4 else (128, 255, 170, 255)
                                                     for x in range(8)] for y in range(8)]))}

    def coat(factor=1.0, roughness=0.0, **rest):
        return {"KHR_materials_clearcoat": {"clearcoatFactor": factor, "clearcoatRoughnessFactor": roughness, **rest}}

    def specular(weight=1.0, color=(1.0, 1.0, 1.0), **rest):
        return {"KHR_materials_specular": {"specularFactor": weight, "specularColorFactor": list(color), **rest}}

    def sheen(color, roughness):
        return {"KHR_materials_sheen": {"sheenColorFactor": list(color), "sheenRoughnessFactor": roughness}}

    def film(thickness, ior=1.3):
        return {"KHR_materials_iridescence": {"iridescenceFactor": 1.0, "iridescenceIor": ior,
                                              "iridescenceThicknessMaximum": thickness}}

    def brushed(strength, rotation=0.0, **rest):
        return {"KHR_materials_anisotropy": {"anisotropyStrength": strength, "anisotropyRotation": rotation, **rest}}

    def leaf(factor, color=(1.0, 1.0, 1.0), **rest):
        return {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": factor,
                                                       "diffuseTransmissionColorFactor": list(color), **rest}}

    def volume(color, distance):
        return {"KHR_materials_volume": {"thicknessFactor": 0.6, "attenuationColor": list(color),
                                         "attenuationDistance": distance}}

    glass = {"KHR_materials_transmission": {"transmissionFactor": 1.0}}
    half_glass = {"KHR_materials_transmission": {"transmissionFactor": 0.5}}
    wall = g.material("wall", roughness=0.8, doubleSided=False)
    g.doc["materials"][wall]["pbrMetallicRoughness"]["baseColorTexture"] = {"index": wall_texture}
    quads = [
        g.material("painted", (0.6, 0.05, 0.05, 1.0), roughness=0.5, extensions=coat(roughness=0.05),
                   normalTexture=normal),
        g.material("bumpy_coat", (0.05, 0.1, 0.5, 1.0), roughness=0.6,
                   extensions=coat(roughness=0.1, clearcoatNormalTexture=normal)),
        g.material("coated_blend", (0.2, 0.7, 0.3, 0.4), roughness=0.4, extensions=coat(0.8, 0.1),
                   alphaMode="BLEND", doubleSided=True),
        g.material("coated_glass", (0.8, 0.9, 1.0, 1.0), extensions={**glass, **coat(roughness=0.4)},
                   doubleSided=True),
        g.material("both", (0.3, 0.3, 0.3, 1.0), roughness=0.4, extensions={
            **specular(color=(2.0, 1.0, 0.2), specularTexture=ramps),
            **coat(roughness=1.0, clearcoatTexture=ramps, clearcoatRoughnessTexture=ramps)}),
        g.material("tinted_glass", roughness=0.1, doubleSided=True, extensions={
            **glass, **specular(1.0, (1.0, 0.4, 0.1)), "KHR_materials_ior": {"ior": 2.0}}),
    ]
    balls = [
        g.material("coated_metal", (0.9, 0.6, 0.2, 1.0), metallic=1.0, roughness=0.5, extensions=coat()),
        g.material("no_specular", (0.5, 0.2, 0.5, 1.0), roughness=0.2, extensions=specular(0.0)),
        g.material("coated_emitter", (0.1, 0.1, 0.1, 1.0), roughness=0.9, extensions=coat(roughness=0.2),
                   emissiveFactor=[0.1, 0.3, 0.4]),
    ]
    row_quads = [
        g.material("brushed", (0.9, 0.7, 0.5, 1.0), metallic=1.0, roughness=0.4, normalTexture={**normal, "scale": 0.3},
                   extensions=brushed(1.0, 0.4, anisotropyTexture=turns)),
        g.material("filmed_glass", roughness=0.1, doubleSided=True, extensions={**glass, **film(420.0, 1.8)}),
    ]
    row_balls = [
        g.material("coated_velvet", (0.2, 0.02, 0.05, 1.0), roughness=0.9,
                   extensions={**sheen((1.0, 0.6, 0.7), 0.4), **coat(roughness=0.1)}),
        g.material("all_three", (0.6, 0.5, 0.4, 1.0), metallic=0.8, roughness=0.35,
                   extensions={**sheen((0.1, 0.2, 0.4), 0.5), **film(350.0), **brushed(0.8, 0.8)}),
    ]
    side_quads = [
        g.material("coated_leaf", (0.1, 0.4, 0.05, 1.0), roughness=0.6, doubleSided=True, extensions={
            **leaf(0.8, (0.5, 1.0, 0.2), diffuseTransmissionTexture=ramps), **sheen((0.3, 0.3, 0.5), 0.5),
            **coat(0.6, 0.2)}),
        g.material("blended_leaf", (0.7, 0.3, 0.1, 0.6), roughness=0.7, doubleSided=True, alphaMode="BLEND",
                   extensions=leaf(1.0, (1.0, 0.6, 0.2))),
    ]
    side_balls = [
        g.material("coated_cup", (0.9, 0.85, 0.8, 1.0), roughness=0.5, extensions={
            **leaf(0.7), **volume((0.9, 0.5, 0.3), 0.5), **coat(roughness=0.1)}),
        g.material("coated_prism", roughness=0.05, extensions={
            **glass, **volume((0.7, 0.9, 1.0), 1.0), "KHR_materials_dispersion": {"dispersion": 5.0},
            **film(300.0), **coat(0.7, 0.05)}),
        g.material("milk_glass", (0.9, 0.95, 1.0, 1.0), roughness=0.1, extensions={
            **half_glass, **leaf(0.6, (1.0, 0.8, 0.6)), **volume((0.6, 0.8, 1.0), 0.8),
            "KHR_materials_dispersion": {"dispersion": 3.0}}),
        g.material("brushed_half_metal", (0.8, 0.6, 0.5, 1.0), metallic=0.5, roughness=0.4, extensions={
            **leaf(1.0, (1.0, 0.3, 0.2)), **brushed(0.8, 0.5)}),
    ]
    columns = [side_quads[0], side_balls[0], side_quads[1], *side_balls[1:]]
    g.mesh("wall", [g.flat(quad(0.0, 0.0, -2.0, 11.0, 11.0), wall)])
    places = [((i % 3 - 1) * 2.0, 3.0 - i // 3 * 2.0) for i in range(9)] + [(i * 1.7 - 2.55, -3.0) for i in range(4)]
    places += [(i // 3 * 8.0 - 4.0, 3.0 - i % 3 * 2.0) for i in range(6)]
    for m, (cx, cy) in zip(quads + balls + row_quads + row_balls + columns, places, strict=True):
        name = g.doc["materials"][m]["name"]
        if m in balls + row_balls + side_balls:
            rings, segments = 12, 24
            pos, nrm, idx = uv_sphere(0.7, rings, segments)
            pos = [c + (cx, cy, 0.0)[k % 3] for k, c in enumerate(pos)]
            uvs = [c for r in range(rings + 1) for s in range(segments + 1) for c in (s / segments, r / rings)]
            g.mesh(name, [g.primitive(pos, nrm, idx, m, uvs)])
        else:
            g.mesh(name, [g.flat(quad(cx, cy, 0.0, 1.4, 1.4), m)])
    g.doc["extensionsUsed"] = ["KHR_lights_punctual", "KHR_materials_anisotropy", "KHR_materials_clearcoat",
                               "KHR_materials_diffuse_transmission", "KHR_materials_dispersion", "KHR_materials_ior",
                               "KHR_materials_iridescence", "KHR_materials_sheen", "KHR_materials_specular",
                               "KHR_materials_transmission", "KHR_materials_volume"]
    g.doc["extensions"] = {"KHR_lights_punctual": {"lights": [
        {"name": "front", "type": "point", "color": [1.0, 0.95, 0.9], "intensity": 40.0},
        {"name": "back", "type": "point", "color": [0.7, 0.8, 1.0], "intensity": 20.0}]}}
    g.node({"name": "front", "translation": [0.5, 1.0, 4.0], "extensions": {"KHR_lights_punctual": {"light": 0}}})
    g.node({"name": "back", "translation": [-1.0, 0.5, -1.0], "extensions": {"KHR_lights_punctual": {"light": 1}}})
    g.doc["cameras"] = [{"type": "perspective",
                         "perspective": {"yfov": 0.9, "znear": 0.1, "aspectRatio": 1.0}}]
    g.node({"name": "camera", "translation": [0.0, 0.0, 8.5], "camera": 0})
    return g.encode()


def turned(positions, normals, around_x, around_y, at):
    """Positions and normals turned about X, then Y, and moved by `at`."""
    cx, sx, cy, sy = math.cos(around_x), math.sin(around_x), math.cos(around_y), math.sin(around_y)

    def turn(values, move):
        out = []
        for x, y, z in zip(*[iter(values)] * 3, strict=True):
            y, z = cx * y - sx * z, sx * y + cx * z
            out += [cy * x + sy * z + move[0], y + move[1], cy * z - sy * x + move[2]]
        return out

    return turn(positions, at), turn(normals, (0.0, 0.0, 0.0))


def dispersion():
    """Glass that splits light in front of thin lines, in a 3 by 2 grid.

    From the top left: a smooth tilted slab, a ball and a slab whose volume tints red and blue apart; a rough
    slab, a weakly dispersing one, and a slab behind an opaque box that its rays hit. The camera has no far plane.
    """
    g = Gltf()
    lines = [[(235, 235, 235, 255) if x % 16 == 3 or y % 16 == 11 else (15, 15, 18, 255) for x in range(128)]
             for y in range(128)]
    wall = g.material("wall", roughness=1.0, doubleSided=False, extensions={"KHR_materials_unlit": {}})
    g.doc["materials"][wall]["pbrMetallicRoughness"]["baseColorTexture"] = {
        "index": g.png_texture(png_rgba(128, 128, lines))}

    def prism(name, strength, thickness, roughness=0.0, **volume):
        return g.material(name, roughness=roughness, extensions={
            "KHR_materials_transmission": {"transmissionFactor": 1.0},
            "KHR_materials_volume": {"thicknessFactor": thickness, **volume},
            "KHR_materials_dispersion": {"dispersion": strength}})

    cases = [
        prism("smooth", 6.0, 1.2),
        prism("ball", 3.0, 1.4),
        prism("tinted", 6.0, 1.2, attenuationColor=[0.3, 0.8, 0.4], attenuationDistance=1.0),
        prism("rough", 10.0, 1.2, 0.15),
        prism("weak", 0.6, 1.2),
        prism("behind", 6.0, 1.2),
    ]
    solid = g.material("solid", (0.9, 0.5, 0.1, 1.0), roughness=0.8)
    g.mesh("wall", [g.flat(quad(0.0, 0.0, -1.5, 9.0, 9.0), wall)])
    for i, m in enumerate(cases):
        at = ((i % 3 - 1) * 2.0, 1.0 - i // 3 * 2.0, 0.0)
        name = g.doc["materials"][m]["name"]
        if name == "ball":
            pos, nrm, idx = uv_sphere(0.8, 24, 48)
            pos, nrm = turned(pos, nrm, 0.0, 0.0, at)
        else:
            pos, nrm, idx = box(0.0, 0.0, 0.0, 1.5, 1.5, 0.2)
            pos, nrm = turned(pos, nrm, 0.5, 0.6, at)
        prims = [g.primitive(pos, nrm, idx, m)]
        if name == "behind":
            prims.append(g.primitive(*box(at[0] - 0.4, at[1] - 0.2, 0.9, 0.3, 0.6, 0.2), solid))
        g.mesh(name, prims)
    g.doc["extensionsUsed"] = ["KHR_materials_dispersion", "KHR_materials_transmission", "KHR_materials_unlit",
                               "KHR_materials_volume"]
    g.doc["cameras"] = [{"type": "perspective",
                         "perspective": {"yfov": 0.8, "znear": 0.1, "aspectRatio": 1.0}}]
    g.node({"name": "camera", "translation": [0.0, 0.0, 5.0], "camera": 0})
    return g.encode()


def glowing():
    """Shapes that light passes through, lit from behind by a sun, a spot and a point light, over a floor.

    From the left: a closed shell, a masked two-sided sheet and a shell in the shadow of an opaque board.
    """
    g = Gltf()
    holes = [[(255, 255, 255, 0 if (x // 2 + y // 2) % 2 else 255) for x in range(8)] for y in range(8)]
    mask = {"index": g.png_texture(png_rgba(8, 8, holes))}

    def through(factor, color):
        return {"KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": factor,
                                                       "diffuseTransmissionColorFactor": color}}

    floor = g.material("floor", (0.3, 0.3, 0.3, 1.0), roughness=0.9)
    shell = g.material("shell", (0.4, 0.35, 0.3, 1.0), roughness=0.8, extensions=through(0.9, [1.0, 0.7, 0.4]))
    sheet = g.material("sheet", (0.3, 0.5, 0.2, 1.0), roughness=0.8, alphaMode="MASK", doubleSided=True,
                       extensions=through(0.8, [0.5, 0.9, 0.2]))
    g.doc["materials"][sheet]["pbrMetallicRoughness"]["baseColorTexture"] = mask
    board = g.material("board", (0.4, 0.4, 0.8, 1.0), roughness=0.9)
    g.mesh("floor", [g.primitive([-5.0, 0.0, -5.0, 5.0, 0.0, -5.0, 5.0, 0.0, 5.0, -5.0, 0.0, 5.0],
                                 [0.0, 1.0, 0.0] * 4, [0, 2, 1, 0, 3, 2], floor)])
    for name, x in (("left", -2.2), ("right", 2.2)):
        pos, nrm, idx = uv_sphere(0.8, 24, 48)
        pos = [c + (x, 0.8, 0.0)[k % 3] for k, c in enumerate(pos)]
        g.mesh(name, [g.primitive(pos, nrm, idx, shell)])
    g.mesh("sheet", [g.flat(quad(0.0, 1.0, 0.0, 1.6, 1.8), sheet)])
    g.mesh("board", [g.primitive(*box(2.9, 0.9, -1.4, 1.2, 1.8, 0.1), board)])
    g.doc["extensionsUsed"] = ["KHR_lights_punctual", "KHR_materials_diffuse_transmission"]
    g.doc["extensions"] = {"KHR_lights_punctual": {"lights": [
        {"name": "sun", "type": "directional", "color": [1.0, 0.95, 0.85], "intensity": 1.0},
        {"name": "spot", "type": "spot", "color": [0.7, 0.8, 1.0], "intensity": 15.0,
         "spot": {"innerConeAngle": 0.6, "outerConeAngle": 0.8}},
        {"name": "lamp", "type": "point", "color": [1.0, 0.6, 0.5], "intensity": 8.0}]}}

    def lit_from(light, at, down, around):
        # Lights shine along -Z: about X down from the horizon, then about Y.
        a, b = down / 2.0, around / 2.0
        turn = [math.cos(b) * -math.sin(a), math.sin(b) * math.cos(a), math.sin(b) * math.sin(a),
                math.cos(b) * math.cos(a)]
        g.node({"name": g.doc["extensions"]["KHR_lights_punctual"]["lights"][light]["name"],
                "translation": list(at), "rotation": [round(c, 6) for c in turn],
                "extensions": {"KHR_lights_punctual": {"light": light}}})

    lit_from(0, (0.0, 4.0, -4.0), 0.7, math.pi - 0.3)
    lit_from(1, (0.0, 3.5, -3.5), 0.7, math.pi)
    lit_from(2, (3.8, 2.0, -3.2), 0.0, 0.0)
    g.doc["cameras"] = [{"type": "perspective",
                         "perspective": {"yfov": 0.8, "znear": 0.1, "aspectRatio": 1.0}}]
    # Looks down by 0.35 rad.
    g.node({"name": "camera", "translation": [0.0, 3.0, 6.5],
            "rotation": [round(-math.sin(0.175), 6), 0.0, 0.0, round(math.cos(0.175), 6)], "camera": 0})
    return g.encode()


def played():
    """Materials, a texture transform, a light, a lens and a node's visibility that one animation of 2 seconds moves.

    From the left, in front of a checkered wall. Above, a ball that turns to thick glass, one that gets a coat and one
    that gets a film; below, a cutout whose cutoff rises, a turning texture and a box that comes after a second.
    """
    g = Gltf()
    checker = [[(230, 230, 230, 255) if (x // 4 + y // 4) % 2 else (40, 40, 40, 255) for x in range(32)]
               for y in range(32)]
    corner = [[(240, 90, 60, 255) if x < 8 and y < 8 else (60, 140, 220, 255) if (x + y) % 8 else (250, 250, 250, 255)
               for x in range(16)] for y in range(16)]
    steps = [[(120, 200, 90, 16 * (x // 2) + 8) for x in range(32)] for _ in range(4)]
    checker, corner, steps = (
        {"index": g.png_texture(png_rgba(len(t[0]), len(t), t))} for t in (checker, corner, steps))

    def textured(name, texture, **rest):
        index = g.material(name, roughness=0.6, **rest)
        g.doc["materials"][index]["pbrMetallicRoughness"]["baseColorTexture"] = texture
        return index

    wall = textured("wall", checker)
    glass = g.material("glass", (0.6, 0.9, 0.7, 1.0), roughness=0.05,
                       extensions={"KHR_materials_transmission": {}, "KHR_materials_volume": {}})
    coated = g.material("coated", (0.8, 0.2, 0.15, 1.0), roughness=0.9, extensions={"KHR_materials_clearcoat": {}})
    filmed = g.material("filmed", (0.3, 0.3, 0.35, 1.0), metallic=1.0, roughness=0.2,
                        extensions={"KHR_materials_iridescence": {}})
    cutout = textured("cutout", steps, alphaMode="MASK", doubleSided=True)
    turned_texture = textured("turned", {**corner, "extensions": {"KHR_texture_transform": {}}})
    box_material = g.material("box", (0.9, 0.7, 0.2, 1.0), roughness=0.5)

    g.mesh("wall", [g.flat(quad(0.0, 0.0, -1.5, 9.0, 7.0), wall)])
    for x, name, material in ((-1.8, "glass", glass), (0.0, "coated", coated), (1.8, "filmed", filmed)):
        pos, nrm, idx = uv_sphere(0.75, 24, 48)
        pos = [c + (x, 0.9, 0.0)[k % 3] for k, c in enumerate(pos)]
        g.mesh(name, [g.primitive(pos, nrm, idx, material)])
    g.mesh("cutout", [g.flat(quad(-1.8, -0.9, 0.0, 1.5, 1.5), cutout)])
    g.mesh("turned", [g.flat(quad(0.0, -0.9, 0.0, 1.5, 1.5), turned_texture)])
    g.mesh("box", [g.primitive(*box(1.8, -0.9, 0.0, 1.2, 1.2, 0.6), box_material)])
    hidden = len(g.doc["nodes"]) - 1
    g.doc["nodes"][hidden]["extensions"] = {"KHR_node_visibility": {"visible": False}}
    g.doc["extensions"] = {"KHR_lights_punctual": {"lights": [
        {"name": "lamp", "type": "point", "color": [1.0, 0.95, 0.9], "intensity": 10.0}]}}
    g.node({"name": "lamp", "translation": [1.0, 2.0, 3.5], "extensions": {"KHR_lights_punctual": {"light": 0}}})
    g.doc["cameras"] = [{"type": "perspective",
                         "perspective": {"yfov": 0.8, "znear": 0.1, "aspectRatio": 1.0}}]
    g.node({"name": "camera", "translation": [0.0, 0.0, 7.5], "camera": 0})

    kinds = {1: "SCALAR", 2: "VEC2", 3: "VEC3"}
    times = g.accessor(f32([0.0, 1.0, 2.0]), 5126, 3, "SCALAR", None, ([0.0], [2.0]))
    animation = {"name": "all", "channels": [], "samplers": []}

    def move(pointer, *keys, interpolation="LINEAR", component=5126):
        size = len(keys[0])
        flat = [v for key in keys for v in key]
        raw = f32(flat) if component == 5126 else bytes(flat)
        output = g.accessor(raw, component, len(keys), kinds[size], None)
        animation["samplers"].append({"input": times, "output": output, "interpolation": interpolation})
        animation["channels"].append({"sampler": len(animation["samplers"]) - 1, "target": {
            "path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": pointer}}}})

    def layer(material, extension, name):
        return f"/materials/{material}/extensions/KHR_materials_{extension}/{name}"

    transform = f"/materials/{turned_texture}/pbrMetallicRoughness/baseColorTexture/extensions/KHR_texture_transform/"
    move(layer(glass, "transmission", "transmissionFactor"), [0.0], [0.0], [1.0])
    move(layer(glass, "volume", "thicknessFactor"), [0.0], [0.0], [1.2])
    move(layer(coated, "clearcoat", "clearcoatFactor"), [0.0], [0.5], [1.0])
    move(layer(coated, "clearcoat", "clearcoatRoughnessFactor"), [0.6], [0.3], [0.0])
    move(layer(filmed, "iridescence", "iridescenceFactor"), [0.0], [1.0], [1.0])
    move(layer(filmed, "iridescence", "iridescenceThicknessMaximum"), [200.0], [400.0], [700.0])
    move(f"/materials/{cutout}/alphaCutoff", [0.1], [0.5], [0.9])
    move(transform + "offset", [0.0, 0.0], [0.25, 0.0], [0.25, 0.5])
    move(transform + "rotation", [0.0], [0.5], [1.5])
    move(transform + "scale", [1.0, 1.0], [2.0, 1.0], [2.0, 3.0])
    move(f"/nodes/{hidden}/extensions/KHR_node_visibility/visible", [0], [1], [1], interpolation="STEP", component=5121)
    move("/extensions/KHR_lights_punctual/lights/0/color", [1.0, 0.95, 0.9], [1.0, 0.5, 0.3], [0.4, 0.6, 1.0])
    move("/extensions/KHR_lights_punctual/lights/0/intensity", [10.0], [30.0], [50.0])
    move("/cameras/0/perspective/yfov", [0.8], [0.78], [0.72])
    g.doc["animations"] = [animation]
    g.doc["extensionsUsed"] = [
        "KHR_animation_pointer", "KHR_lights_punctual", "KHR_materials_clearcoat", "KHR_materials_iridescence",
        "KHR_materials_transmission", "KHR_materials_volume", "KHR_node_visibility", "KHR_texture_transform"]
    return g.encode()


def rough_diffuse_fbx():
    """Three matte spheres of one mesh, of diffuse roughness 0, 0.5 and 1 in 3ds Max's physical material.

    A sun shines past the viewer's shoulder, where rough surfaces look flat.
    """
    pos, nrm, idx = uv_sphere(1.0, 16, 32)

    def array(kind, values, form):
        return f"{kind}: *{len(values)} {{\n\t\t\ta: {','.join(form(v) for v in values)}\n\t\t}}"

    def real(value):
        return f"{value + 0.0:.6f}".replace("-0.000000", "0.000000")

    # The last index of a polygon is stored inverted.
    polygons = [~i if k % 3 == 2 else i for k, i in enumerate(idx)]
    connections = []
    mesh = 1
    objects = [f"""\tGeometry: {mesh}, "Geometry::ball", "Mesh" {{
\t\t{array("Vertices", pos, real)}
\t\t{array("PolygonVertexIndex", polygons, str)}
\t\tLayerElementNormal: 0 {{
\t\t\tMappingInformationType: "ByVertice"
\t\t\tReferenceInformationType: "Direct"
\t\t\t{array("Normals", nrm, real)}
\t\t}}
\t}}
\tNodeAttribute: 2, "NodeAttribute::sun", "Light" {{
\t\tProperties70:  {{
\t\t\tP: "LightType", "enum", "", "",1
\t\t\tP: "Intensity", "Number", "", "A",200
\t\t}}
\t}}
\tModel: 3, "Model::sun", "Light" {{
\t\tProperties70:  {{
\t\t\tP: "Lcl Rotation", "Lcl Rotation", "", "A",70,20,0
\t\t}}
\t}}
"""]
    for number, roughness in enumerate((0.0, 0.5, 1.0), 1):
        model, material = number * 10, number * 10 + 1
        objects.append(f"""\tModel: {model}, "Model::ball{number}", "Mesh" {{
\t\tProperties70:  {{
\t\t\tP: "Lcl Translation", "Lcl Translation", "", "A",{number * 2.2 - 4.4:.1f},0,0
\t\t}}
\t}}
\tMaterial: {material}, "Material::rough{number}", "" {{
\t\tShadingModel: "unknown"
\t\tProperties70:  {{
\t\t\tP: "3dsMax", "Compound", "", ""
\t\t\tP: "3dsMax|ClassIDa", "int", "Integer", "",1030429932
\t\t\tP: "3dsMax|ClassIDb", "int", "Integer", "",-559038463
\t\t\tP: "3dsMax|Parameters", "Compound", "", ""
\t\t\tP: "3dsMax|Parameters|base_weight", "Float", "", "A",1
\t\t\tP: "3dsMax|Parameters|base_color", "ColorAndAlpha", "", "A",0.5,0.35,0.3,1
\t\t\tP: "3dsMax|Parameters|reflectivity", "Float", "", "A",0
\t\t\tP: "3dsMax|Parameters|roughness", "Float", "", "A",1
\t\t\tP: "3dsMax|Parameters|diff_roughness", "Float", "", "A",{roughness}
\t\t}}
\t}}
""")
        connections += [f'\tC: "OO",{a},{b}\n' for a, b in ((model, 0), (mesh, model), (material, model))]
    connections += ['\tC: "OO",3,0\n', '\tC: "OO",2,3\n']
    text = ("; FBX 7.5.0 project file\nFBXHeaderExtension:  {\n\tFBXVersion: 7500\n}\nObjects:  {\n" +
            "".join(objects) + "}\nConnections:  {\n" + "".join(connections) + "}\n")
    return text.encode()


# The additive fixtures each hold a lit panel and, in front of it and offset up and right, a flare
# the format marks additive, so the flare covers part of the panel and part of the background.
PANEL_COLOR = (0.35, 0.45, 0.6)
FLARE_COLOR = (1.0, 0.55, 0.15)


def lwo_s0(text):
    """An LWO string: NUL-terminated, padded to an even length."""
    raw = text.encode() + b"\0"
    return raw + b"\0" * (len(raw) % 2)


def lwo_chunk(kind, body):
    return kind + struct.pack(">I", len(body)) + body


def lwo_subchunk(kind, body):
    return kind + struct.pack(">H", len(body)) + body


def lwo_surface(name, color, additive=None):
    # Each value is followed by its envelope index, 0 for none.
    body = lwo_s0(name) + lwo_s0("")
    body += lwo_subchunk(b"COLR", struct.pack(">3fH", *color, 0))
    body += lwo_subchunk(b"DIFF", struct.pack(">fH", 1.0, 0))
    if additive is not None:
        body += lwo_subchunk(b"ADTR", struct.pack(">fH", additive, 0))
    return lwo_chunk(b"SURF", body)


def additive_lwo():
    """An LWO2 panel and a flare with 75% additive transparency (ADTR).

    LightWave is left-handed and Y-up with the viewer on -Z, so the flare sits at lower Z and each
    polygon winds clockwise seen from there.
    """
    points, polygons = [], []
    for cx, cy, z, half in ((0.0, 0.0, 0.0, 1.0), (0.5, 0.5, -0.5, 0.6)):
        polygons.append([len(points) + k for k in range(4)])
        points += [(cx + dx * half, cy + dy * half, z) for dx, dy in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    pols = b"FACE" + b"".join(struct.pack(">5H", 4, *p) for p in polygons)
    ptag = b"SURF" + b"".join(struct.pack(">2H", i, i) for i in range(len(polygons)))
    body = b"LWO2"
    body += lwo_chunk(b"TAGS", lwo_s0("panel") + lwo_s0("flare"))
    body += lwo_chunk(b"LAYR", struct.pack(">2H3f", 0, 0, 0.0, 0.0, 0.0) + lwo_s0("glow"))
    body += lwo_chunk(b"PNTS", b"".join(struct.pack(">3f", *p) for p in points))
    body += lwo_chunk(b"POLS", pols)
    body += lwo_chunk(b"PTAG", ptag)
    body += lwo_surface("panel", PANEL_COLOR)
    body += lwo_surface("flare", FLARE_COLOR, additive=0.75)
    return lwo_chunk(b"FORM", body)


def tga(color, size=2):
    """An uncompressed 24-bit TGA of one color, stored top row first."""
    bgr = bytes(round(255 * c) for c in reversed(color))
    header = struct.pack("<BBB5xHHHHBB", 0, 0, 2, 0, 0, size, size, 24, 0x20)
    return header + bgr * (size * size)


# Quake 3 keeps models under models/ and shader scripts under scripts/, three levels up; Assimp
# looks for scripts/<model directory>.shader there. Paths in the files are relative to that root.
MD3_ROOT = "additive/md3/"
MD3_MODEL = "models/mapobjects/glow/"


def md3_surface(name, texture, cx, cy, z, half):
    """One quad facing +Z, its triangles clockwise from the front as Quake 3 stores them."""
    corners = [(cx + dx * half, cy + dy * half, z) for dx, dy in ((-1, -1), (-1, 1), (1, 1), (1, -1))]
    uvs = [(0.0, 1.0), (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]
    shaders = struct.pack("<64sI", (MD3_MODEL + texture).encode(), 0)
    triangles = struct.pack("<6I", 0, 1, 2, 0, 2, 3)
    st = b"".join(struct.pack("<2f", *uv) for uv in uvs)
    # Positions in 1/64 units; normal 0 encodes +Z as latitude and longitude 0.
    xyz = b"".join(struct.pack("<3hH", *(round(64 * c) for c in p), 0) for p in corners)
    header_size = 108
    ofs_shaders = header_size
    ofs_triangles = ofs_shaders + len(shaders)
    ofs_st = ofs_triangles + len(triangles)
    ofs_xyz = ofs_st + len(st)
    ofs_end = ofs_xyz + len(xyz)
    header = struct.pack("<4s64si4I5i", b"IDP3", name.encode(), 0, 1, 1, len(corners), 2,
                         ofs_triangles, ofs_shaders, ofs_st, ofs_xyz, ofs_end)
    return header + shaders + triangles + st + xyz


def additive_md3():
    """An MD3 panel without a shader and a flare whose shader stage blends `add`."""
    surfaces = md3_surface("panel", "panel.tga", 0.0, 0.0, 0.0, 1.0)
    surfaces += md3_surface("flare", "flare.tga", 0.5, 0.5, 0.5, 0.6)
    header_size, frame_size = 108, 56
    ofs_frames = header_size
    ofs_surfaces = ofs_frames + frame_size
    ofs_eof = ofs_surfaces + len(surfaces)
    header = struct.pack("<4si64si8i", b"IDP3", 15, (MD3_MODEL + "glow.md3").encode(), 0, 1, 0, 2, 0,
                         ofs_frames, ofs_surfaces, ofs_surfaces, ofs_eof)
    frame = struct.pack("<10f16s", -1.0, -1.0, 0.0, 1.1, 1.1, 0.5, 0.0, 0.0, 0.0, 1.6, b"frame0")
    return header + frame + surfaces


def additive_shader():
    return (f"{MD3_MODEL}flare\n{{\n\t{{\n\t\tmap {MD3_MODEL}flare.tga\n\t\tblendFunc add\n\t}}\n}}\n"
            .encode())


def additive_mdl():
    """A Half-Life MDL with an embedded panel texture and an additive flare texture.

    Half-Life is Z-up and faces the viewer toward -Y, which Assimp turns into +Z; triangle strips
    wind clockwise from the front. One bone at the origin carries every vertex.
    """
    header_size, bone_size, bodypart_size, model_size, mesh_size, texture_size = 244, 112, 76, 112, 20, 80
    quads = ((0.0, 0.0, 0.0, 1.0), (0.5, -0.5, 0.5, 0.6))
    verts = []
    for cx, y, cz, half in quads:
        # Strip order: bottom left, top left, bottom right, top right.
        verts += [(cx + dx * half, y, cz + dz * half) for dx, dz in ((-1, -1), (-1, 1), (1, -1), (1, 1))]
    size = 2
    ofs_bones = header_size
    ofs_bodyparts = ofs_bones + bone_size
    ofs_models = ofs_bodyparts + bodypart_size
    ofs_meshes = ofs_models + model_size
    ofs_vertinfo = ofs_meshes + 2 * mesh_size
    ofs_norminfo = ofs_vertinfo + len(verts)
    ofs_verts = ofs_norminfo + 4  # one bone byte, padded to 4
    ofs_norms = ofs_verts + 12 * len(verts)
    ofs_tricmds = ofs_norms + 12
    tricmds = []
    for quad in range(2):
        # A 4-vertex strip: vertex, normal, s, t per corner, then the 0 terminator.
        cmd = [4]
        for k, (s, t) in enumerate(((0, size), (0, 0), (size, size), (size, 0))):
            cmd += [4 * quad + k, 0, s, t]
        tricmds.append(struct.pack(f"<{len(cmd) + 1}h", *cmd, 0))
    ofs_textures = ofs_tricmds + sum(len(c) for c in tricmds)
    ofs_skins = ofs_textures + 2 * texture_size
    ofs_texdata = ofs_skins + 4
    texel_size = size * size + 256 * 3

    out = bytearray()
    out += struct.pack("<4si64si15f", b"IDST", 10, b"glow.mdl", 0, *([0.0] * 15))
    counts = [0,                       # unused
              1, ofs_bones,            # bones
              0, 0, 0, 0,              # bone controllers, hitboxes
              0, 0, 0, 0,              # sequences, sequence groups
              2, ofs_textures, ofs_texdata,
              2, 1, ofs_skins,         # skin references, skin families
              1, ofs_bodyparts,
              0, 0,                    # attachments
              0, 0, 0, 0,              # unused
              0, 0]                    # transitions
    out += struct.pack("<27i", *counts)
    out += struct.pack("<32sii6i6f6f", b"root", -1, 0, *([-1] * 6), *([0.0] * 6), *([1.0] * 6))
    out += struct.pack("<64siii", b"body", 1, 0, ofs_models)
    out += struct.pack("<64sif10i", b"glow", 0, 0.0, 2, ofs_meshes, len(verts), ofs_vertinfo, ofs_verts,
                       1, ofs_norminfo, ofs_norms, 0, 0)
    offset = ofs_tricmds
    for skin, cmd in enumerate(tricmds):
        out += struct.pack("<5i", 2, offset, skin, 1, 0)
        offset += len(cmd)
    out += bytes(len(verts)) + bytes(4)
    out += b"".join(struct.pack("<3f", *v) for v in verts)
    out += struct.pack("<3f", 0.0, -1.0, 0.0)
    out += b"".join(tricmds)
    # 0x20 is STUDIO_NF_ADDITIVE.
    for i, (name, flags) in enumerate((("panel.bmp", 0), ("flare.bmp", 0x20))):
        out += struct.pack("<64s4i", name.encode(), flags, size, size, ofs_texdata + i * texel_size)
    out += struct.pack("<2h", 0, 1)
    for color in (PANEL_COLOR, FLARE_COLOR):
        palette = bytes(round(255 * c) for c in color) + bytes(255 * 3)
        out += bytes(size * size) + palette
    out[72:76] = struct.pack("<i", len(out))  # the header's file length
    return bytes(out)


def srgb_byte(linear):
    c = min(max(linear, 0.0), 1.0)
    c = c * 12.92 if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055
    return round(255 * c)


# The lightmap room: a floor and a back wall share one material whose Collada ambient texture is a
# lightmap on UV set 1, and a pillar has a plain material. The atlas holds the floor on its left
# half and the wall on its right, with a margin, and its v runs up as Collada's does.
ROOM_LIGHT = (-1.5, 3.0, 1.5)
ATLAS = (128, 64)


def floor_uv1(x, z):
    return 0.02 + 0.46 * (x + 2) / 4, 0.02 + 0.96 * (2 - z) / 4


def wall_uv1(x, y):
    return 0.52 + 0.46 * (x + 2) / 4, 0.02 + 0.96 * y / 2.5


def baked(p, shadow):
    """Linear baked light at p: an ambient floor, falloff from ROOM_LIGHT and a soft shadow."""
    d = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, ROOM_LIGHT, strict=True)))
    return (0.2 + 0.9 * max(0.0, 1.25 - d / 5.0)) * shadow


def floor_shadow(x, z):
    # The pillar's soft shadow, stretched away from the light.
    along = ((x - 0.3) * 0.7071 - (z + 0.3) * 0.7071) - 0.8
    across = (x - 0.3) * 0.7071 + (z + 0.3) * 0.7071
    return 1 - 0.7 * math.exp(-(along * along / 0.35 + across * across / 0.04))


def lightmap_baked_png():
    w, h = ATLAS
    rows = []
    for j in range(h):
        v = 1 - (j + 0.5) / h
        row = []
        for i in range(w):
            u = (i + 0.5) / w
            if u < 0.5:
                x = (u - 0.02) / 0.46 * 4 - 2
                z = 2 - (v - 0.02) / 0.96 * 4
                light = baked((x, 0.0, z), floor_shadow(x, z))
                tint = (1.0, 0.92, 0.8)
            else:
                x = (u - 0.52) / 0.46 * 4 - 2
                y = (v - 0.02) / 0.96 * 2.5
                light = baked((x, y, -2.0), 1.0)
                tint = (0.85, 0.9, 1.0)
            row.append(tuple(srgb_byte(light * t) for t in tint) + (255,))
        rows.append(row)
    return png_rgba(w, h, rows)


def lightmap_base_png():
    size, cell = 64, 8
    rows = []
    for j in range(size):
        row = []
        for i in range(size):
            row.append((214, 196, 160, 255) if (i // cell + j // cell) % 2 else (150, 112, 84, 255))
        rows.append(row)
    return png_rgba(size, size, rows)


def lightmap_dae():
    """The lightmap room as Collada, which Assimp reads the ambient texture of as a lightmap."""
    def fmt(values):
        return " ".join(f"{v:.6g}" for v in values)

    room = {"pos": [], "nrm": [], "uv0": [], "uv1": [], "idx": []}

    def quad(corners, normal, uv1):
        first = len(room["pos"]) // 3
        for c in corners:
            room["pos"] += list(c)
            room["nrm"] += list(normal)
            room["uv0"] += [(c[0] + 2) / 2, (c[2] + 2) / 2 if normal[1] else c[1] / 2]
            room["uv1"] += list(uv1(c))
        room["idx"] += [first, first + 1, first + 2, first, first + 2, first + 3]

    # Counterclockwise from the side the normal faces.
    quad([(-2, 0, 2), (2, 0, 2), (2, 0, -2), (-2, 0, -2)], (0, 1, 0), lambda c: floor_uv1(c[0], c[2]))
    quad([(-2, 0, -2), (2, 0, -2), (2, 2.5, -2), (-2, 2.5, -2)], (0, 0, 1), lambda c: wall_uv1(c[0], c[1]))
    pillar_pos, pillar_nrm, pillar_idx = box(0.3, 0.6, -0.3, 0.5, 1.2, 0.5)

    def geometry(name, pos, nrm, idx, uvs, material):
        sources = [f'    <source id="{name}-positions"><float_array id="{name}-positions-array" '
                   f'count="{len(pos)}">{fmt(pos)}</float_array><technique_common><accessor '
                   f'source="#{name}-positions-array" count="{len(pos) // 3}" stride="3"><param name="X" '
                   'type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
                   '</accessor></technique_common></source>',
                   f'    <source id="{name}-normals"><float_array id="{name}-normals-array" '
                   f'count="{len(nrm)}">{fmt(nrm)}</float_array><technique_common><accessor '
                   f'source="#{name}-normals-array" count="{len(nrm) // 3}" stride="3"><param name="X" '
                   'type="float"/><param name="Y" type="float"/><param name="Z" type="float"/>'
                   '</accessor></technique_common></source>']
        inputs = [f'      <input semantic="VERTEX" source="#{name}-vertices" offset="0"/>',
                  f'      <input semantic="NORMAL" source="#{name}-normals" offset="0"/>']
        for k, uv in enumerate(uvs):
            sources.append(f'    <source id="{name}-uv{k}"><float_array id="{name}-uv{k}-array" '
                           f'count="{len(uv)}">{fmt(uv)}</float_array><technique_common><accessor '
                           f'source="#{name}-uv{k}-array" count="{len(uv) // 2}" stride="2"><param '
                           'name="S" type="float"/><param name="T" type="float"/></accessor>'
                           '</technique_common></source>')
            inputs.append(f'      <input semantic="TEXCOORD" source="#{name}-uv{k}" offset="0" set="{k}"/>')
        return "\n".join([
            f'  <geometry id="{name}-mesh" name="{name}"><mesh>', *sources,
            f'    <vertices id="{name}-vertices"><input semantic="POSITION" source="#{name}-positions"/>'
            '</vertices>',
            f'    <triangles material="{material}" count="{len(idx) // 3}">', *inputs,
            f'      <p>{" ".join(str(i) for i in idx)}</p>', "    </triangles>", "  </mesh></geometry>"])

    def surface(sid, image):
        return (f'      <newparam sid="{sid}-surface"><surface type="2D"><init_from>{image}</init_from>'
                f'</surface></newparam>\n      <newparam sid="{sid}-sampler"><sampler2D><source>'
                f'{sid}-surface</source></sampler2D></newparam>')

    doc = "\n".join([
        '<?xml version="1.0" encoding="utf-8"?>',
        '<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">',
        '<asset><contributor><authoring_tool>tests/fixtures/make_fixtures.py</authoring_tool>'
        '</contributor><unit name="meter" meter="1"/><up_axis>Y_UP</up_axis></asset>',
        '<library_images>',
        '  <image id="base"><init_from>lightmap_base.png</init_from></image>',
        '  <image id="baked"><init_from>lightmap_baked.png</init_from></image>',
        '</library_images>',
        '<library_effects>',
        '  <effect id="room-effect"><profile_COMMON>',
        surface("base", "base"), surface("baked", "baked"),
        '    <technique sid="common"><lambert>',
        '      <ambient><texture texture="baked-sampler" texcoord="UVSET1"/></ambient>',
        '      <diffuse><texture texture="base-sampler" texcoord="UVSET0"/></diffuse>',
        '    </lambert></technique>',
        '  </profile_COMMON></effect>',
        '  <effect id="pillar-effect"><profile_COMMON><technique sid="common"><lambert>',
        '    <diffuse><color>0.55 0.6 0.7 1</color></diffuse>',
        '  </lambert></technique></profile_COMMON></effect>',
        '</library_effects>',
        '<library_cameras><camera id="view-camera" name="view"><optics><technique_common><perspective>'
        '<yfov>40</yfov><aspect_ratio>1.333333</aspect_ratio><znear>0.1</znear><zfar>50</zfar>'
        '</perspective></technique_common></optics></camera></library_cameras>',
        '<library_materials>',
        '  <material id="room" name="room"><instance_effect url="#room-effect"/></material>',
        '  <material id="pillar" name="pillar"><instance_effect url="#pillar-effect"/></material>',
        '</library_materials>',
        '<library_geometries>',
        geometry("room", room["pos"], room["nrm"], room["idx"], [room["uv0"], room["uv1"]], "room-symbol"),
        geometry("pillar", pillar_pos, pillar_nrm, pillar_idx, [], "pillar-symbol"),
        '</library_geometries>',
        '<library_visual_scenes><visual_scene id="scene">',
        '  <node id="room" name="room"><instance_geometry url="#room-mesh"><bind_material>'
        '<technique_common><instance_material symbol="room-symbol" target="#room">'
        '<bind_vertex_input semantic="UVSET0" input_semantic="TEXCOORD" input_set="0"/>'
        '<bind_vertex_input semantic="UVSET1" input_semantic="TEXCOORD" input_set="1"/>'
        '</instance_material></technique_common></bind_material></instance_geometry></node>',
        '  <node id="pillar" name="pillar"><instance_geometry url="#pillar-mesh"><bind_material>'
        '<technique_common><instance_material symbol="pillar-symbol" target="#pillar"/>'
        '</technique_common></bind_material></instance_geometry></node>',
        '  <node id="view" name="view"><lookat>2.6 3.4 5.4 0.1 0.7 -0.3 0 1 0</lookat>'
        '<instance_camera url="#view-camera"/></node>',
        '</visual_scene></library_visual_scenes>',
        '<scene><instance_visual_scene url="#scene"/></scene>',
        '</COLLADA>',
    ])
    return (doc + "\n").encode()


FIXTURES = {
    "blend_stack.gltf": blend_stack,
    "points.ply": points_ply,
    "z_up.stl": z_up_stl,
    "ibl.gltf": ibl,
    "spot_wide.gltf": spot_wide,
    "transmission.gltf": transmission,
    "layers.gltf": layers,
    "dispersion.gltf": dispersion,
    "glowing.gltf": glowing,
    "played.gltf": played,
    "rough_diffuse.fbx": rough_diffuse_fbx,
    "additive/glow.lwo": additive_lwo,
    "additive/glow.mdl": additive_mdl,
    MD3_ROOT + MD3_MODEL + "glow.md3": additive_md3,
    MD3_ROOT + MD3_MODEL + "panel.tga": lambda: tga(PANEL_COLOR),
    MD3_ROOT + MD3_MODEL + "flare.tga": lambda: tga(FLARE_COLOR),
    MD3_ROOT + "scripts/glow.shader": additive_shader,
    "lightmap.dae": lightmap_dae,
    "lightmap_base.png": lightmap_base_png,
    "lightmap_baked.png": lightmap_baked_png,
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
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    for name in stale:
        print(f"{name} differs from its generator; run tests/fixtures/make_fixtures.py")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
