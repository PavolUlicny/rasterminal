"""What the suites that run the real binary share: its path, PNG files, small glTF models and the
test case base."""

import argparse
import array
import base64
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests/fixtures/spot_wide.gltf"
GPU_DEVICE = os.environ.get("RASTERMINAL_GPU_DEVICE", "0")

# The binary under test, set by main().
RASTERMINAL = None


def write_png(path, channels, rows):
    """Writes 8-bit RGB or RGBA `rows` of bytes, as read_png returns them."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))

    header = struct.pack(">IIBBBBB", len(rows[0]) // channels, len(rows), 8, {3: 2, 4: 6}[channels], 0, 0, 0)
    Path(path).write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                           + chunk(b"IDAT", zlib.compress(b"".join(b"\0" + row for row in rows)))
                           + chunk(b"IEND", b""))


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


class Gltf:
    """A glTF under construction, all its data in one buffer."""

    def __init__(self):
        self.data = bytearray()
        self.views = []
        self.accessors = []

    def accessor(self, fmt, values, kind, bounds=False):
        """Appends `values` as array type `fmt` (f, H or I); returns the accessor's index."""
        packed = array.array(fmt, values)
        width = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[kind]
        entry = {"bufferView": len(self.views), "componentType": {"f": 5126, "H": 5123, "I": 5125}[fmt],
                 "count": len(packed) // width, "type": kind}
        if bounds:
            entry["min"] = [min(packed[i::width]) for i in range(width)]
            entry["max"] = [max(packed[i::width]) for i in range(width)]
        if sys.byteorder == "big":
            packed.byteswap()
        raw = packed.tobytes()
        self.views.append({"buffer": 0, "byteOffset": len(self.data), "byteLength": len(raw)})
        self.data += raw
        self.accessors.append(entry)
        return len(self.accessors) - 1

    def text(self, uri=None, **members):
        """The document, its buffer in the file `uri` or embedded. `members` add to its top level and
        replace the one node, which has mesh 0."""
        uri = uri or "data:application/octet-stream;base64," + base64.b64encode(self.data).decode()
        return json.dumps({"asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}],
                           "nodes": [{"mesh": 0}], "buffers": [{"byteLength": len(self.data), "uri": uri}],
                           "bufferViews": self.views, "accessors": self.accessors, **members})


def moving_triangle(animations=1, **node):
    """A glTF triangle whose node moves 1 unit along +x over 1 s, in each of `animations`. `node`
    adds to the node's members."""
    gltf = Gltf()
    positions = gltf.accessor("f", (-0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0), "VEC3", True)
    times = gltf.accessor("f", (0, 1), "SCALAR", True)
    steps = gltf.accessor("f", (-0.5, 0, 0, 0.5, 0, 0), "VEC3")
    return gltf.text(nodes=[{"mesh": 0, **node}],
                     meshes=[{"primitives": [{"attributes": {"POSITION": positions}}]}],
                     animations=[{"channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}}],
                                  "samplers": [{"input": times, "output": steps}]}] * animations)


class BinaryTest(unittest.TestCase):
    def temporary_directory(self):
        path = Path(tempfile.mkdtemp(prefix="rasterminal-test-"))
        self.addCleanup(shutil.rmtree, path, ignore_errors=True)
        return path

    def run_binary(self, *args, env=None, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, preexec_fn=None):
        """The finished process of the binary without a config file: stdout in bytes, stderr as text."""
        merged = dict(os.environ)
        merged.pop("RASTERMINAL_CPU_ISA", None)
        merged.update(env or {})
        proc = subprocess.run([str(RASTERMINAL), "--no-config", *map(str, args)], check=False, env=merged,
                              stdin=stdin, stdout=stdout, stderr=subprocess.PIPE, timeout=300, preexec_fn=preexec_fn)
        proc.stderr = proc.stderr.decode(errors="replace")
        return proc

    def skip_without_gpu(self, status, stderr):
        """Skips a test whose binary found no GPU device, or fails it where the run requires one."""
        if status != 0 and "no GPU backend" in stderr:
            if os.environ.get("RASTERMINAL_REQUIRE_GPU") == "1":
                self.fail(stderr)
            self.skipTest(stderr.strip())


def main():
    global RASTERMINAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--rasterminal", required=True, type=Path)
    args, rest = parser.parse_known_args()
    RASTERMINAL = args.rasterminal.resolve()
    unittest.main(argv=[sys.argv[0], *rest])
