#!/usr/bin/env python3
"""The headless modes through the real binary: --output, --bench and their errors.

  test_headless.py --rasterminal BIN [unittest arguments]

GPU cases use the Vulkan driver the environment selects (VK_DRIVER_FILES) and the device that
RASTERMINAL_GPU_DEVICE names (index 0 when unset). Without a device they skip, unless
RASTERMINAL_REQUIRE_GPU=1.
"""

import argparse
import array
import base64
import json
import math
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

try:
    import resource
except ImportError:  # Windows, where a thread's default stack is 1 MiB and no limit applies
    resource = None

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests/fixtures/spot_wide.gltf"


def find_lavapipe():
    """The lavapipe manifest VK_DRIVER_FILES names, or the installed one for this architecture.
    Fedora, Arch and Alpine keep the architecture in the file name, and multilib systems install
    one per architecture."""
    named = Path(os.environ.get("VK_DRIVER_FILES", ""))
    if named.name.startswith("lvp_icd") and named.suffix == ".json" and named.exists():
        return named
    icd = Path("/usr/share/vulkan/icd.d")
    for name in (f"lvp_icd.{platform.machine()}.json", "lvp_icd.json"):
        if (icd / name).exists():
            return icd / name
    return icd / "lvp_icd.json"


LAVAPIPE = find_lavapipe()
# The TSan run hides the Vulkan drivers with a missing VK_DRIVER_FILES: a driver is uninstrumented
# code TSan reports races in. Tests that point the loader at lavapipe skip there too.
HIDDEN_DRIVERS = os.environ.get("VK_DRIVER_FILES", "") != "" and not Path(os.environ["VK_DRIVER_FILES"]).exists()
USE_LAVAPIPE = LAVAPIPE.exists() and not HIDDEN_DRIVERS
TIMEOUT = 300

RASTERMINAL = None

# The deepest Collada node tree the import accepts (MAX_COLLADA_DEPTH in
# src/import/formats/assimp_prechecks.cpp), counting the visual scene as a level.
COLLADA_MAX_DEPTH = 2048


def collada_chain(levels):
    """A triangle at the bottom of a node tree `levels` deep, the visual scene included."""
    nodes = levels - 1
    return f"""<?xml version="1.0" encoding="utf-8"?>
<COLLADA xmlns="http://www.collada.org/2005/11/COLLADASchema" version="1.4.1">
<library_geometries><geometry id="tri"><mesh>
<source id="p"><float_array id="pa" count="9">0 0 0 1 0 0 0 1 0</float_array>
<technique_common><accessor source="#pa" count="3" stride="3"><param name="X" type="float"/>
<param name="Y" type="float"/><param name="Z" type="float"/></accessor></technique_common></source>
<vertices id="v"><input semantic="POSITION" source="#p"/></vertices>
<triangles count="1"><input semantic="VERTEX" source="#v" offset="0"/><p>0 1 2</p></triangles>
</mesh></geometry></library_geometries>
<library_visual_scenes><visual_scene id="s">{"<node>" * nodes}<instance_geometry url="#tri"/>{"</node>" * nodes}
</visual_scene></library_visual_scenes>
<scene><instance_visual_scene url="#s"/></scene>
</COLLADA>
"""


def moving_triangle(animations=1):
    """A glTF triangle whose node moves 1 unit along +x over 1 s, in each of `animations`."""
    data = struct.pack("<9f", -0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0)
    data += struct.pack("<2f", 0, 1)
    data += struct.pack("<6f", -0.5, 0, 0, 0.5, 0, 0)
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": len(data),
                     "uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 36},
                        {"buffer": 0, "byteOffset": 36, "byteLength": 8},
                        {"buffer": 0, "byteOffset": 44, "byteLength": 24}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3",
                       "min": [-0.5, -0.5, 0], "max": [0.5, 0.5, 0]},
                      {"bufferView": 1, "componentType": 5126, "count": 2, "type": "SCALAR", "min": [0], "max": [1]},
                      {"bufferView": 2, "componentType": 5126, "count": 2, "type": "VEC3"}],
        "animations": [{"channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                        "samplers": [{"input": 1, "output": 2}]}] * animations,
    }
    return json.dumps(gltf)


def two_color_png(path, size):
    """A size by size RGB PNG, its top half one color and its bottom half another."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    top, bottom = b"\0" + bytes((200, 120, 40)) * size, b"\0" + bytes((40, 120, 200)) * size
    raw = top * (size // 2) + bottom * (size - size // 2)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
                           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def textured_quad(image_uri):
    """A glTF quad facing +Z with the image at `image_uri` as its base color texture."""
    data = struct.pack("<12f", -1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0)
    data += struct.pack("<8f", 0, 1, 1, 1, 1, 0, 0, 0)
    data += struct.pack("<6H", 0, 1, 2, 0, 2, 3)
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2,
                                    "material": 0}]}],
        "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
        "textures": [{"source": 0}],
        "images": [{"uri": image_uri}],
        "buffers": [{"byteLength": len(data),
                     "uri": "data:application/octet-stream;base64," + base64.b64encode(data).decode()}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": 48},
                        {"buffer": 0, "byteOffset": 48, "byteLength": 32},
                        {"buffer": 0, "byteOffset": 80, "byteLength": 12}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                       "min": [-1, -1, 0], "max": [1, 1, 0]},
                      {"bufferView": 1, "componentType": 5126, "count": 4, "type": "VEC2"},
                      {"bufferView": 2, "componentType": 5123, "count": 6, "type": "SCALAR"}],
    }
    return json.dumps(gltf)


def triangle_soup(count, bin_name):
    """A glTF of `count` separate triangles in a row along +x, with its buffer in the file
    `bin_name` beside it; returns the glTF and the buffer's bytes."""
    data = array.array("f")
    for i in range(count):
        x = i * 0.001
        data.extend((x, 0, 0, x + 0.001, 0, 0, x, 0.001, 0))
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}}]}],
        "buffers": [{"byteLength": len(data) * 4, "uri": bin_name}],
        "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(data) * 4}],
        "accessors": [{"bufferView": 0, "componentType": 5126, "count": count * 3, "type": "VEC3",
                       "min": [0, 0, 0], "max": [count * 0.001, 0.001, 0]}],
    }
    return json.dumps(gltf), data.tobytes()


def fallback_scene():
    """A glTF with a draw of every kind the GPU triangle paths take: an instanced box, a mirrored
    one, a morphed one, a masked grid whose vertex alphas cut triangles apart, a blended grid whose
    vertex colors are not planar across a quad (so shading the wrong triangle of a quad shows),
    points and segments, all under a point light."""
    data = bytearray()
    views, accessors = [], []

    def accessor(fmt, values, kind, minmax=False):
        start = len(data)
        data.extend(struct.pack("<" + fmt * len(values), *values))
        views.append({"buffer": 0, "byteOffset": start, "byteLength": len(data) - start})
        width = {"SCALAR": 1, "VEC3": 3, "VEC4": 4}[kind]
        entry = {"bufferView": len(views) - 1, "componentType": 5125 if fmt == "I" else 5126,
                 "count": len(values) // width, "type": kind}
        if minmax:
            entry["min"] = [min(values[i::3]) for i in range(3)]
            entry["max"] = [max(values[i::3]) for i in range(3)]
        accessors.append(entry)
        return len(accessors) - 1

    corners = [(x, y, z) for z in (-0.4, 0.4) for y in (-0.4, 0.4) for x in (-0.4, 0.4)]
    box_positions = accessor("f", [c for corner in corners for c in corner], "VEC3", True)
    box_indices = accessor("I", [0, 2, 1, 1, 2, 3, 4, 5, 6, 5, 7, 6, 0, 1, 4, 1, 5, 4, 2, 6, 3, 3, 6, 7,
                                 0, 4, 2, 2, 4, 6, 1, 3, 5, 3, 7, 5], "SCALAR")
    lift = accessor("f", [c for corner in corners for c in (0.0, 0.3 if corner[1] > 0 else 0.0, 0.0)],
                    "VEC3", True)
    grid = [(x * 0.4 - 0.6, y * 0.4 - 0.6, 0.0) for y in range(4) for x in range(4)]
    grid_positions = accessor("f", [c for point in grid for c in point], "VEC3", True)
    grid_colors = accessor("f", [c for i in range(16) for c in (1.0, 0.8, 0.2, float((i + i // 4) % 2))],
                           "VEC4")
    shades = accessor("f", [c for i in range(16) for c in ((i * 7 % 16) / 15, (i * 11 % 16) / 15, (i * 5 % 16) / 15, 1.0)],
                      "VEC4")
    grid_indices = accessor("I", [i for y in range(3) for x in range(3)
                                  for i in (y * 4 + x, y * 4 + x + 1, y * 4 + x + 5,
                                            y * 4 + x, y * 4 + x + 5, y * 4 + x + 4)], "SCALAR")
    dots = accessor("f", [-0.3, 0.0, 0.0, 0.0, 0.2, 0.0, 0.3, 0.0, 0.1, 0.1, -0.2, 0.2], "VEC3", True)
    segments = accessor("I", [0, 1, 1, 2, 2, 3], "SCALAR")

    def material(color, **extra):
        return {"pbrMetallicRoughness": {"baseColorFactor": color, "metallicFactor": 0.0}, **extra}

    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [{"nodes": list(range(9))}],
        "nodes": [
            {"mesh": 0},
            {"mesh": 0, "translation": [1.2, 0, 0]},
            {"mesh": 0, "translation": [-1.2, 0, 0], "scale": [-1, 1, 1]},
            {"mesh": 1, "translation": [0, 1.0, 0]},
            {"mesh": 2, "translation": [0, 0.3, 1.0]},
            {"mesh": 3, "translation": [0.7, 0.2, 1.3]},
            {"mesh": 4, "translation": [-1.0, 1.0, 0.6]},
            {"mesh": 5, "translation": [1.0, 1.0, 0.6]},
            {"translation": [0.5, 2.5, 2.0], "extensions": {"KHR_lights_punctual": {"light": 0}}},
        ],
        "meshes": [
            {"primitives": [{"attributes": {"POSITION": box_positions}, "indices": box_indices, "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": box_positions}, "indices": box_indices, "material": 0,
                             "targets": [{"POSITION": lift}]}], "weights": [0.6]},
            {"primitives": [{"attributes": {"POSITION": grid_positions, "COLOR_0": grid_colors},
                             "indices": grid_indices, "material": 1}]},
            {"primitives": [{"attributes": {"POSITION": grid_positions, "COLOR_0": shades}, "indices": grid_indices,
                             "material": 2}]},
            {"primitives": [{"attributes": {"POSITION": dots}, "mode": 0, "material": 0}]},
            {"primitives": [{"attributes": {"POSITION": dots}, "indices": segments, "mode": 1, "material": 0}]},
        ],
        "materials": [
            material([0.8, 0.3, 0.2, 1.0]),
            material([1.0, 1.0, 1.0, 1.0], alphaMode="MASK", alphaCutoff=0.5, doubleSided=True),
            material([1.0, 1.0, 1.0, 0.5], alphaMode="BLEND", doubleSided=True),
        ],
        "extensionsUsed": ["KHR_lights_punctual"],
        "extensions": {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 40}]}},
        "buffers": [{"byteLength": len(data),
                     "uri": "data:application/octet-stream;base64," + base64.b64encode(bytes(data)).decode()}],
        "bufferViews": views,
        "accessors": accessors,
    }
    return json.dumps(gltf)


def read_png(path):
    """(width, height, channels, rows): 8-bit RGB or RGBA, rows unfiltered."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", "not a PNG"
    pos = 8
    idat = b""
    width = height = channels = None
    while pos < len(data):
        length, kind = struct.unpack(">I4s", data[pos:pos + 8])
        body = data[pos + 8:pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, depth, color = struct.unpack(">IIBB", body[:10])
            assert depth == 8, f"bit depth {depth}"
            channels = {2: 3, 6: 4}[color]
        elif kind == b"IDAT":
            idat += body
    raw = zlib.decompress(idat)
    stride = width * channels
    rows = []
    previous = bytearray(stride)
    for y in range(height):
        start = y * (stride + 1)
        kind = raw[start]
        line = bytearray(raw[start + 1:start + 1 + stride])
        for x in range(stride):
            left = line[x - channels] if x >= channels else 0
            up = previous[x]
            corner = previous[x - channels] if x >= channels else 0
            if kind == 1:
                line[x] = (line[x] + left) & 0xFF
            elif kind == 2:
                line[x] = (line[x] + up) & 0xFF
            elif kind == 3:
                line[x] = (line[x] + (left + up) // 2) & 0xFF
            elif kind == 4:
                p = left + up - corner
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                pred = left if pa <= pb and pa <= pc else (up if pb <= pc else corner)
                line[x] = (line[x] + pred) & 0xFF
        rows.append(bytes(line))
        previous = line
    return width, height, channels, rows


def gpu_device():
    return os.environ.get("RASTERMINAL_GPU_DEVICE", "0")


def gpu_required():
    return os.environ.get("RASTERMINAL_REQUIRE_GPU") == "1"


class HeadlessTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="headless-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def run_binary(self, *args, env=None, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE):
        merged = dict(os.environ)
        merged.pop("RASTERMINAL_CPU_ISA", None)
        merged.update(env or {})
        return subprocess.run([str(RASTERMINAL), "--no-config", *map(str, args)], env=merged, stdin=stdin,
                              stdout=stdout, stderr=subprocess.PIPE, timeout=TIMEOUT)

    def output(self, name, *args, env=None):
        """Renders FIXTURE to a PNG in the temporary directory; returns (process, path)."""
        path = self.tmp / name
        proc = self.run_binary("--output", path, *args, FIXTURE, env=env)
        return proc, path

    def assert_ok(self, proc):
        self.assertEqual(proc.returncode, 0, proc.stderr.decode(errors="replace"))

    def test_cpu_png(self):
        proc, path = self.output("cpu.png", "--backend", "cpu", "--size", "64x48")
        self.assert_ok(proc)
        self.assertEqual(proc.stdout, b"")
        width, height, channels, rows = read_png(path)
        self.assertEqual((width, height, channels), (64, 48, 3))
        # The fixture covers a band across the middle and leaves the left and right columns to the
        # background: a vertical gradient, light at the top. PNG output dithers, which moves each code
        # by at most one step.
        def near(a, b):
            return all(abs(x - y) <= 1 for x, y in zip(a, b))

        for row in rows:
            self.assertTrue(near(row[:3], row[-3:]), (row[:3], row[-3:]))
        self.assertGreater(sum(rows[0][:3]), sum(rows[-1][:3]))
        self.assertTrue(any(not near(row[x:x + 3], row[:3]) for row in rows for x in range(0, len(row), 3)),
                        "no geometry drawn")

    def test_default_size(self):
        proc, path = self.output("default.png", "--backend", "cpu", "--supersample", "1")
        self.assert_ok(proc)
        # The header alone: decoding this many pixels in Python is slow. Color type 2 is RGB.
        self.assertEqual(struct.unpack(">IIBB", path.read_bytes()[16:26]), (1920, 1080, 8, 2))

    def test_transparent_background(self):
        proc, path = self.output("alpha.png", "--backend", "cpu", "--size", "16x8", "--transparent-background")
        self.assert_ok(proc)
        width, height, channels, rows = read_png(path)
        self.assertEqual(channels, 4)
        alphas = [row[x] for row in rows for x in range(3, len(row), 4)]
        self.assertEqual(alphas[0], 0)
        self.assertEqual(alphas[-1], 0)
        self.assertIn(255, alphas)

    # The CPU backend's image does not depend on the thread count. The environment
    # background is the case whose rows the pool splits.
    def test_thread_count_does_not_change_the_image(self):
        common = ["--backend", "cpu", "--size", "320x200", "--background", "environment"]
        one, one_path = self.output("j1.png", "-j", "1", *common)
        many, many_path = self.output("j16.png", "-j", "16", *common)
        self.assert_ok(one)
        self.assert_ok(many)
        self.assertEqual(one_path.read_bytes(), many_path.read_bytes())

    # --output never reads the terminal: with stdin a pipe nobody writes, a read would block.
    def test_output_leaves_stdin_alone(self):
        path = self.tmp / "stdin.png"
        proc = subprocess.Popen([str(RASTERMINAL), "--no-config", "--backend", "cpu", "--size", "8x8", "--output",
                                 str(path), str(FIXTURE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE)
        try:
            proc.wait(timeout=60)
        finally:
            proc.kill()
            proc.stdin.close()
            stdout = proc.stdout.read()
            proc.stdout.close()
            proc.stderr.close()
        self.assertEqual(proc.returncode, 0)
        self.assertEqual(stdout, b"")
        self.assertTrue(path.exists())

    def test_progress_line_absent_when_stderr_is_not_a_terminal(self):
        proc, _ = self.output("quiet.png", "--backend", "cpu", "--size", "8x8")
        self.assert_ok(proc)
        # The Windows CRT writes every line end as CR LF; a progress line is a CR alone.
        self.assertIsNone(re.search(rb"\r(?!\n)", proc.stderr))

    def skip_without_gpu(self, proc):
        if proc.returncode != 0 and b"no GPU backend" in proc.stderr:
            reason = proc.stderr.decode(errors="replace").strip()
            if gpu_required():
                self.fail(reason)
            self.skipTest(reason)

    def assert_no_vulkan_messages(self, proc):
        """The Vulkan layer prints each validation message with one of these prefixes."""
        self.assertNotIn(b"vulkan error: ", proc.stderr)
        self.assertNotIn(b"vulkan warning: ", proc.stderr)

    def gpu_run(self, name, *args):
        proc, path = self.output(name, "--backend", "gpu", "--gpu", gpu_device(), *args)
        self.skip_without_gpu(proc)
        return proc, path

    # The backgrounds are byte-identical on both backends. Shaded pixels may differ by one code
    # from float rounding, and coverage of pixels on triangle edges may differ, a few pixels of
    # this image.
    def test_gpu_png_matches_cpu(self):
        gpu, gpu_path = self.gpu_run("gpu.png", "--size", "64x48")
        self.assert_ok(gpu)
        self.assert_no_vulkan_messages(gpu)
        cpu, cpu_path = self.output("cpu.png", "--backend", "cpu", "--size", "64x48")
        self.assert_ok(cpu)
        gpu_png, cpu_png = read_png(gpu_path), read_png(cpu_path)
        self.assertEqual(gpu_png[:3], cpu_png[:3])
        differing = sum(1 for g, c in zip(gpu_png[3], cpu_png[3]) for x in range(0, len(g), 3)
                        if max(abs(a - b) for a, b in zip(g[x:x + 3], c[x:x + 3])) > 1)
        self.assertLessEqual(differing, 16)

    # The ground catcher lies under the model. In the plane of a floor it would show the background
    # through it in the pixels where rounding puts it in front.
    def test_ground_keeps_a_floor_at_the_models_lowest_point(self):
        corners = struct.pack("<12f", -1, 0.137, -1, -1, 0.137, 1, 1, 0.137, 1, 1, 0.137, -1)
        data = corners + struct.pack("<6H", 0, 1, 2, 0, 2, 3)
        model = self.tmp / "floor.gltf"
        model.write_text(json.dumps({
            "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
            "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "material": 0}]}],
            "materials": [{"doubleSided": True, "extensions": {"KHR_materials_unlit": {}},
                           "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 1]}}],
            "accessors": [{"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3",
                           "min": [-1, 0.137, -1], "max": [1, 0.137, 1]},
                          {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"}],
            "bufferViews": [{"buffer": 0, "byteLength": 48}, {"buffer": 0, "byteOffset": 48, "byteLength": 12}],
            "buffers": [{"byteLength": len(data), "uri": "data:application/octet-stream;base64," +
                         base64.b64encode(data).decode()}]}))

        def floor_pixels(backend, yaw, *look):
            path = self.tmp / "floor.png"
            proc = self.run_binary("--output", path, "--size", "160x120", "--supersample", "1", "--no-fxaa",
                                   "--pitch", "-25", "--yaw", yaw, *backend, *look, model)
            if "gpu" in backend:
                self.skip_without_gpu(proc)
            self.assert_ok(proc)
            return sum(1 for row in read_png(path)[3] for x in range(0, len(row), 3) if row[x] - row[x + 2] > 100)

        for backend in (("--backend", "cpu"), ("--backend", "gpu", "--gpu", gpu_device())):
            for yaw in ("10", "25", "40", "55"):
                with self.subTest(backend=backend[1], yaw=yaw):
                    without = floor_pixels(backend, yaw)
                    self.assertGreater(without, 1000)
                    self.assertEqual(floor_pixels(backend, yaw, "--ground"), without)

    # RASTERMINAL_GPU_VULKAN_FALLBACKS draws every triangle the way a device without geometry
    # shaders, multi-draw indirect or dynamic rendering does: the same bytes as the full paths.
    # On Metal, or on a Vulkan device that already lacks those features, both runs take one path.
    def test_gpu_fallbacks_match_the_full_paths(self):
        model = self.tmp / "fallbacks.gltf"
        model.write_text(fallback_scene())
        for name, look in (("shaded", ("--shadows", "--ground", "--edges")), ("wireframe", ("--style", "wireframe"))):
            images = []
            for fallbacks in ("", "1"):
                path = self.tmp / f"{name}{fallbacks}.png"
                proc = self.run_binary("--output", path, "--backend", "gpu", "--gpu", gpu_device(), "--size", "96x72",
                                       *look, model, env={"RASTERMINAL_GPU_VULKAN_FALLBACKS": fallbacks})
                self.skip_without_gpu(proc)
                self.assert_ok(proc)
                self.assert_no_vulkan_messages(proc)
                images.append(path.read_bytes())
            self.assertEqual(images[0], images[1], name)

    # Textures that miss the GPU memory budget load at a smaller size with a note. The budget is
    # 12 MiB above the sizes a failing upload names, each rounded up to a mebibyte: the 2048 by
    # 2048 texture takes 21 MiB with its chain, and 5 MiB from level 1 on.
    def test_gpu_memory_budget_note(self):
        two_color_png(self.tmp / "texture.png", 2048)
        model = self.tmp / "quad.gltf"
        model.write_text(textured_quad("texture.png"))
        args = ("--backend", "gpu", "--gpu", gpu_device(), "--size", "64x48", "--environment", "none", model)
        probe = self.run_binary("--output", self.tmp / "probe.png", *args,
                                env={"RASTERMINAL_GPU_MEMORY_BUDGET": str(1 << 20)})
        self.skip_without_gpu(probe)
        err = probe.stderr.decode(errors="replace")
        self.assertEqual(probe.returncode, 1, err)
        sizes = re.search(r"geometry (\d+) MiB, environments (\d+) MiB, materials \d+ MiB, render targets (\d+) MiB",
                          err)
        self.assertIsNotNone(sizes, err)
        budget = (sum(map(int, sizes.groups())) + 12) << 20
        path = self.tmp / "budget.png"
        proc = self.run_binary("--output", path, *args, env={"RASTERMINAL_GPU_MEMORY_BUDGET": str(budget)})
        self.assert_ok(proc)
        self.assertIn(f"note: textures at 1/2 size to fit the GPU memory budget ({budget >> 20} MiB)",
                      proc.stderr.decode(errors="replace"))
        self.assertEqual(read_png(path)[:2], (64, 48))

    def test_gpu_backend_without_a_device_fails_with_the_reason(self):
        proc, path = self.output("none.png", "--backend", "gpu", "--size", "8x8",
                                 env={"VK_DRIVER_FILES": str(self.tmp / "missing_icd.json"),
                                      "RASTERMINAL_GPU_HIDE_METAL": "1"})
        self.assertEqual(proc.returncode, 1)
        err = proc.stderr.decode(errors="replace")
        self.assertIn("rasterminal: no GPU backend: ", err)
        # The reason depends on the machine: no GPU backend in the build, no Vulkan loader (macOS
        # without one), or no driver. The Windows loader can still find a software driver the
        # environment does not hide; it is never picked, and the list names it.
        reasons = ("this build has no GPU backend", "no Vulkan loader found", "Vulkan driver",
                   "GPU devices, by --gpu index:")
        self.assertTrue(any(reason in err for reason in reasons), err)
        self.assertFalse(path.exists())

    # Auto never picks a CPU-type device, so lavapipe alone lists it without using it.
    @unittest.skipUnless(USE_LAVAPIPE, "lavapipe is not installed, or the run hides Vulkan drivers")
    def test_gpu_backend_lists_the_devices_it_found(self):
        proc, _ = self.output("lvp.png", "--backend", "gpu", "--size", "8x8",
                              env={"VK_DRIVER_FILES": str(LAVAPIPE), "RASTERMINAL_GPU_HIDE_METAL": "1"})
        err = proc.stderr.decode(errors="replace")
        if "this build has no GPU backend" in err:
            self.skipTest("built without RASTERMINAL_GPU")
        self.assertEqual(proc.returncode, 1, err)
        self.assertIn("GPU devices, by --gpu index:\n  0: llvmpipe", err)

    def test_auto_backend_falls_back_to_the_cpu(self):
        proc, path = self.output("auto.png", "--backend", "auto", "--size", "64x48",
                                 env={"VK_DRIVER_FILES": str(self.tmp / "missing_icd.json"),
                                      "RASTERMINAL_GPU_HIDE_METAL": "1"})
        self.assert_ok(proc)
        err = proc.stderr.decode(errors="replace")
        self.assertEqual(err.count("note: using the CPU backend: "), 1, err)
        cpu, cpu_path = self.output("cpu.png", "--backend", "cpu", "--size", "64x48")
        self.assert_ok(cpu)
        self.assertEqual(path.read_bytes(), cpu_path.read_bytes())

    # A --gpu that names no device is a mistake in the options, which auto does not hide behind
    # the CPU; a named device the build cannot use still falls back.
    @unittest.skipUnless(USE_LAVAPIPE, "lavapipe is not installed, or the run hides Vulkan drivers")
    def test_auto_backend_rejects_a_gpu_naming_no_device(self):
        env = {"VK_DRIVER_FILES": str(LAVAPIPE), "RASTERMINAL_GPU_HIDE_METAL": "1"}
        for selector, reason in (("7", "no GPU device has index 7"),
                                 ("nosuchgpu", "no GPU device name contains 'nosuchgpu'")):
            proc, path = self.output("none.png", "--backend", "auto", "--gpu", selector, "--size", "8x8", env=env)
            err = proc.stderr.decode(errors="replace")
            if "this build has no GPU backend" in err:
                self.skipTest("built without RASTERMINAL_GPU")
            self.assertEqual(proc.returncode, 1, err)
            self.assertIn("rasterminal: no GPU backend: " + reason, err)
            self.assertIn("GPU devices, by --gpu index:\n  0: llvmpipe", err)
            self.assertFalse(path.exists())
        proc, path = self.output("lvp.png", "--backend", "auto", "--gpu", "llvmpipe", "--size", "8x8", env=env)
        self.assert_ok(proc)

    def bench(self, *args, backend=("--backend", "cpu"), size="64x48"):
        proc = self.run_binary(*backend, "--bench", "5", "--bench-warmup", "1", "--bench-size", size,
                               "--bench-json", *args, FIXTURE)
        self.skip_without_gpu(proc)
        self.assert_ok(proc)
        return json.loads(proc.stdout), proc.stderr.decode(errors="replace")

    # Performance scripts read render_ms, render_p95_ms, load_ms, and with a presenter
    # encode_ms and bytes; without one, encode_ms must be absent so they compare render times.
    def test_bench_json(self):
        report, text = self.bench()
        for key in ("render_ms", "render_p95_ms", "render_max_ms", "readback_ms", "update_ms", "load_ms",
                    "device_ms", "startup_ms", "upload_ms"):
            self.assertIsInstance(report[key], (int, float), key)
        self.assertNotIn("encode_ms", report)
        self.assertNotIn("bytes", report)
        self.assertEqual(report["backend"], "cpu")
        self.assertEqual((report["width"], report["height"], report["frames"]), (64, 48, 5))
        # Without a presenter the bench measures the renderer's base cost, at factor 1.
        self.assertEqual(report["supersample"], 1)
        self.assertGreaterEqual(report["threads"], 1)
        self.assertTrue(report["device"])
        self.assertIn("render", text)
        # Performance reports read the CPU breakdown by these names.
        self.assertEqual([p["name"] for p in report["passes"]], ["front end", "raster", "shading", "composite"])
        for p in report["passes"]:
            self.assertIsInstance(p["ms"], (int, float), p["name"])
            self.assertTrue(math.isfinite(p["ms"]) and p["ms"] >= 0, p)
        self.assertIn("composite", text)

        for graphics in ("kitty", "sixel", "blocks"):
            report, _ = self.bench("--bench-graphics", graphics)
            self.assertEqual(report["graphics"], graphics)
            for key in ("encode_ms", "encode_p95_ms", "write_ms", "write_max_ms", "bytes"):
                self.assertIsInstance(report[key], (int, float), f"{graphics} {key}")
            # Blocks repaint only changed cells, and a background-only image never changes after
            # the warmup frame.
            if graphics != "blocks":
                self.assertGreater(report["bytes"], 0)

    # With a presenter, auto is the largest factor whose samples fit that presenter's budget for
    # the backend. On the CPU, kitty's and sixel's budgets are one sample per pixel at 1280x720.
    def test_bench_auto_follows_the_budget(self):
        for graphics, size, factor in (("kitty", "1280x720", 1), ("sixel", "640x360", 3), ("blocks", "200x224", 4)):
            report, _ = self.bench("--bench-graphics", graphics, size=size)
            self.assertEqual(report["supersample"], factor, graphics)

    # A hardware GPU's kitty budget is 16 samples per pixel at 1280x720; a CPU-type Vulkan device
    # (llvmpipe) takes the CPU budget. Without a presenter the bench stays at factor 1.
    def test_bench_gpu_supersample(self):
        gpu = ("--backend", "gpu", "--gpu", gpu_device())
        report, _ = self.bench(backend=gpu)
        self.assertEqual(report["supersample"], 1)
        report, _ = self.bench("--bench-graphics", "kitty", size="1280x720", backend=gpu)
        software = report["device"].startswith("llvmpipe")
        self.assertEqual(report["supersample"], 1 if software else 4, report["device"])

    # A lost device reloads the scene into the next backend, which renders the frame that was lost
    # and the rest of the sequence. With the hook at 1 each GPU renders one frame: the first loss
    # gets a new GPU, the second the CPU, so each frame matches a plain run on its backend's kind.
    # At 2 the new GPU renders the last two frames.
    def test_output_recovers_from_device_loss(self):
        model = self.tmp / "moving.gltf"
        model.write_text(moving_triangle())
        common = ["--output-fps", "4", "--size", "32x24", model]
        gpu = ("--backend", "gpu", "--gpu", gpu_device())

        def sequence(name, *backend, env=None):
            out = self.tmp / name
            out.mkdir()
            proc = self.run_binary("--output", out / "{frame}.png", *backend, *common, env=env)
            self.skip_without_gpu(proc)
            self.assert_ok(proc)
            return proc.stderr.decode(errors="replace"), [(out / f"{f}.png").read_bytes() for f in range(4)]

        _, plain_gpu = sequence("gpu", *gpu)
        _, plain_cpu = sequence("cpu", "--backend", "cpu")
        err, frames = sequence("lose1", *gpu, env={"RASTERMINAL_GPU_LOSE_AFTER": "1"})
        self.assertEqual(err.count("note: the GPU device was lost (RASTERMINAL_GPU_LOSE_AFTER)"), 2, err)
        self.assertIn("loading the scene again on a new GPU device", err)
        self.assertIn("loading the scene again on the CPU backend", err)
        self.assertEqual(frames, plain_gpu[:2] + plain_cpu[2:])
        err, frames = sequence("lose2", *gpu, env={"RASTERMINAL_GPU_LOSE_AFTER": "2"})
        self.assertEqual(err.count("note: the GPU device was lost"), 1, err)
        self.assertEqual(frames, plain_gpu)

    # Times from two devices do not compare, so a loss ends the bench, also one during the upload.
    def test_bench_stops_on_device_loss(self):
        for hook, value in (("RASTERMINAL_GPU_LOSE_AFTER", "2"), ("RASTERMINAL_GPU_LOSE_AFTER_UPLOADS", "0")):
            with self.subTest(hook=hook):
                proc = self.run_binary("--backend", "gpu", "--gpu", gpu_device(), "--bench", "5", "--bench-warmup",
                                       "1", "--bench-size", "16x8", FIXTURE, env={hook: value})
                self.skip_without_gpu(proc)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, b"")
                self.assertIn(f"rasterminal: --bench: the GPU device was lost ({hook})".encode(), proc.stderr)

    # A scene the GPU cannot hold falls back to the CPU under auto, with the reason, and is an
    # error under gpu. A budget of 1 byte holds no scene.
    def test_upload_falls_back_to_the_cpu(self):
        model = self.tmp / "moving.gltf"
        model.write_text(moving_triangle())
        env = {"RASTERMINAL_GPU_MEMORY_BUDGET": "1"}
        args = ("--gpu", gpu_device(), "--size", "32x24")
        gpu = self.tmp / "gpu.png"
        proc = self.run_binary("--output", gpu, "--backend", "gpu", *args, model, env=env)
        self.skip_without_gpu(proc)
        self.assertEqual(proc.returncode, 1)
        self.assertIn(b"rasterminal: upload: the scene needs ", proc.stderr)
        self.assertFalse(gpu.exists())
        auto = self.tmp / "auto.png"
        proc = self.run_binary("--output", auto, "--backend", "auto", *args, model, env=env)
        self.assert_ok(proc)
        err = proc.stderr.decode(errors="replace")
        self.assertEqual(err.count("note: using the CPU backend: the scene needs "), 1, err)
        cpu = self.tmp / "cpu.png"
        self.assert_ok(self.run_binary("--output", cpu, "--backend", "cpu", "--size", "32x24", model))
        self.assertEqual(auto.read_bytes(), cpu.read_bytes())

    # A device lost during the startup upload counts as a loss: the upload goes to a new device,
    # and after a second loss to the CPU, whose frame matches a plain run. At 0 the hook loses
    # every backend's first upload.
    def test_output_recovers_from_device_loss_during_the_upload(self):
        model = self.tmp / "moving.gltf"
        model.write_text(moving_triangle())
        path = self.tmp / "lost.png"
        proc = self.run_binary("--output", path, "--backend", "gpu", "--gpu", gpu_device(), "--size", "32x24", model,
                               env={"RASTERMINAL_GPU_LOSE_AFTER_UPLOADS": "0"})
        self.skip_without_gpu(proc)
        self.assert_ok(proc)
        err = proc.stderr.decode(errors="replace")
        lost = "note: the GPU device was lost (RASTERMINAL_GPU_LOSE_AFTER_UPLOADS); continuing on "
        self.assertEqual(err.count(lost + "a new GPU device"), 1, err)
        self.assertEqual(err.count(lost + "the CPU backend"), 1, err)
        self.assertNotIn("using the CPU backend", err)
        plain = self.tmp / "plain.png"
        self.assert_ok(self.run_binary("--output", plain, "--backend", "cpu", "--size", "32x24", model))
        self.assertEqual(path.read_bytes(), plain.read_bytes())

    # The animation key skips "all" when two animations move the same thing; the option plays it
    # and says so.
    def test_overlapping_animations_all_notes(self):
        for count, noted in ((2, True), (1, False)):
            model = self.tmp / f"moving{count}.gltf"
            model.write_text(moving_triangle(count))
            proc = self.run_binary("--output", self.tmp / f"all{count}.png", "--animation", "all", "--backend", "cpu",
                                   "--size", "16x8", model)
            self.assert_ok(proc)
            self.assertEqual(b"move the same parts" in proc.stderr, noted, proc.stderr)

    def test_rejected_outputs(self):
        for value, feature in ((str(self.tmp / "f{fram}.png"), "{fram} is not a template"),
                               (str(self.tmp / "f{frame:0}.png"), "the width must be 1 to 9"),
                               (str(self.tmp / "f.jpg"), "the image is a PNG")):
            proc = self.run_binary("--output", value, FIXTURE)
            self.assertEqual(proc.returncode, 2, value)
            self.assertIn(feature, proc.stderr.decode(errors="replace"))
            self.assertEqual(proc.stdout, b"")
        proc = self.run_binary("--output", self.tmp / "f{frame}.png", "--animation-speed", "0", FIXTURE)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("nonzero --animation-speed", proc.stderr.decode(errors="replace"))
        proc = self.run_binary("--output", self.tmp / "x.png", "--screenshot-file", "s{frame}.png", FIXTURE)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--screenshot-file", proc.stderr.decode(errors="replace"))
        self.assertEqual(list(self.tmp.iterdir()), [])

    # A file with --formats is a usage error from the binary too, which answers --formats before
    # it reads the config.
    def test_formats_takes_no_file(self):
        proc = self.run_binary("--formats")
        self.assert_ok(proc)
        self.assertIn(b"Models", proc.stdout)
        proc = self.run_binary("--formats", FIXTURE)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("--formats takes no file", proc.stderr.decode(errors="replace"))
        self.assertEqual(proc.stdout, b"")

    # A directory stands for the models in it, so --output takes one holding a single model and
    # rejects one holding more, or none.
    def test_directories(self):
        models = self.tmp / "models"
        models.mkdir()
        (models / "a.gltf").write_text(moving_triangle())
        (models / "readme.txt").write_text("")
        proc = self.run_binary("--output", self.tmp / "out.png", "--backend", "cpu", "--size", "16x8", models)
        self.assert_ok(proc)
        self.assertEqual(read_png(self.tmp / "out.png")[:2], (16, 8))
        (models / "b.gltf").write_text(moving_triangle())
        proc = self.run_binary("--output", self.tmp / "two.png", models)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("the paths given name 2", proc.stderr.decode(errors="replace"))
        empty = self.tmp / "empty"
        empty.mkdir()
        proc = self.run_binary("--output", self.tmp / "none.png", empty)
        self.assertEqual(proc.returncode, 2)
        self.assertIn("no file in this directory", proc.stderr.decode(errors="replace"))

    @unittest.skipUnless(os.path.exists("/dev/full"), "needs /dev/full")
    def test_a_full_stdout_fails(self):
        bench = ("--bench", "1", "--bench-warmup", "0", "--bench-size", "16x8", "--backend", "cpu", "--bench-json")
        for args in (("--help",), ("--version",), ("--formats",), ("--info", FIXTURE), (*bench, FIXTURE)):
            with self.subTest(args=args), open("/dev/full", "wb") as full:
                proc = self.run_binary(*args, stdout=full)
                self.assertEqual(proc.returncode, 1)
                self.assertIn(b"cannot write to standard output", proc.stderr)

    # An unpacked archive can hold names that are terminal control sequences.
    @unittest.skipIf(os.name == "nt", "Windows file names hold no control characters")
    def test_info_prints_no_control_characters_of_a_file_name(self):
        for name in ("a.gltf", "b\x1b[31m.gltf"):
            (self.tmp / name).write_text(moving_triangle())
        proc = self.run_binary("--info", self.tmp)
        self.assert_ok(proc)
        self.assertNotIn(b"\x1b", proc.stdout)
        self.assertIn(b"b?[31m.gltf", proc.stdout)

    def test_png_to_stdout(self):
        proc = self.run_binary("--output", "-", "--backend", "cpu", "--size", "16x8", FIXTURE)
        self.assert_ok(proc)
        self.assertEqual(proc.stdout[:8], b"\x89PNG\r\n\x1a\n")
        (self.tmp / "out.png").write_bytes(proc.stdout)
        self.assertEqual(read_png(self.tmp / "out.png")[:3], (16, 8, 3))

    def test_counter_takes_the_next_free_number(self):
        for _ in range(2):
            proc = self.run_binary("--output", self.tmp / "{model}_{n}.png", "--backend", "cpu", "--size", "16x8",
                                   FIXTURE)
            self.assert_ok(proc)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["spot_wide_1.png", "spot_wide_2.png"])

    def test_image_sequence(self):
        model = self.tmp / "moving.gltf"
        model.write_text(moving_triangle())
        out = self.tmp / "seq"
        out.mkdir()
        proc = self.run_binary("--output", out / "f_{frame:3}.png", "--output-fps", "4", "--backend", "cpu",
                               "--size", "32x24", model)
        self.assert_ok(proc)
        # One pass of the 1 s animation at 4 fps; its end is the loop's start, so 4 frames.
        names = sorted(p.name for p in out.iterdir())
        self.assertEqual(names, ["f_000.png", "f_001.png", "f_002.png", "f_003.png"])
        self.assertNotEqual(read_png(out / "f_000.png")[3], read_png(out / "f_002.png")[3])

        # Backward from 0.5 s: 0.5 and 0.25, then 0 would be the next pass.
        back = self.tmp / "back"
        back.mkdir()
        proc = self.run_binary("--output", back / "{frame}.png", "--output-fps", "4", "--animation-speed", "-1",
                               "--animation-time", "0.5", "--backend", "cpu", "--size", "32x24", model)
        self.assert_ok(proc)
        self.assertEqual(sorted(p.name for p in back.iterdir()), ["0.png", "1.png"])
        self.assertEqual(read_png(back / "0.png")[3], read_png(out / "f_002.png")[3])

        # A file without animations renders the one frame.
        still = self.tmp / "still"
        still.mkdir()
        proc = self.run_binary("--output", still / "{frame}.png", "--backend", "cpu", "--size", "16x8", FIXTURE)
        self.assert_ok(proc)
        self.assertEqual([p.name for p in still.iterdir()], ["0.png"])

    def test_errors_after_loading(self):
        proc, _ = self.output("camera.png", "--backend", "cpu", "--camera", "nope")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("--camera: the file has no camera named 'nope'", proc.stderr.decode(errors="replace"))

        # The load fails while the device job may still run; the binary waits for it and exits.
        proc = self.run_binary("--backend", "auto", "--output", self.tmp / "x.png", self.tmp / "missing.gltf")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("missing.gltf", proc.stderr.decode(errors="replace"))

    def render_with_small_stack(self, name, model):
        """Renders `model` with the stack limit at 512 KiB, a macOS thread's default stack, which
        on Linux also sizes the main thread and every thread started without a size."""
        path = self.tmp / name
        path.write_text(model)

        def limit():
            _, hard = resource.getrlimit(resource.RLIMIT_STACK)
            soft = 512 * 1024 if hard == resource.RLIM_INFINITY else min(512 * 1024, hard)
            resource.setrlimit(resource.RLIMIT_STACK, (soft, hard))

        env = dict(os.environ)
        env.pop("RASTERMINAL_CPU_ISA", None)
        return subprocess.run([str(RASTERMINAL), "--no-config", "--backend", "cpu", "--size", "8x8", "--output",
                               str(self.tmp / "deep.png"), str(path)], env=env, stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=TIMEOUT, preexec_fn=limit if resource else None)

    # Assimp builds the Collada node tree by recursion, which a tree this deep takes past 1 MiB of
    # stack: the import runs on a thread whose stack is sized for it.
    def test_deep_collada_within_the_limit(self):
        proc = self.render_with_small_stack("deep.dae", collada_chain(COLLADA_MAX_DEPTH))
        self.assert_ok(proc)
        self.assertTrue((self.tmp / "deep.png").exists())

    # One axis past half the CPU backend's 16384-pixel limit, so factor 2 does not fit.
    def test_supersample_note(self):
        proc, _ = self.output("ss.png", "--backend", "cpu", "--size", "8200x8", "--supersample", "2")
        self.assert_ok(proc)
        self.assertIn("--supersample 2 reduced to 1: a 16400x16 render exceeds the backend's limit of 16384 pixels per axis",
                      proc.stderr.decode(errors="replace"))

    # --output's auto asks for factor 4 on either backend; this size fits only factor 1.
    def test_png_auto_supersample(self):
        proc, _ = self.output("auto.png", "--backend", "cpu", "--size", "8200x8")
        self.assert_ok(proc)
        self.assertIn("--supersample auto (4) reduced to 1: a 32800x32 render exceeds the backend's limit",
                      proc.stderr.decode(errors="replace"))


def main():
    global RASTERMINAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--rasterminal", required=True, type=Path)
    args, rest = parser.parse_known_args()
    RASTERMINAL = args.rasterminal.resolve()
    unittest.main(argv=[sys.argv[0], *rest])


if __name__ == "__main__":
    main()
