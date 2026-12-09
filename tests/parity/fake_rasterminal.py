#!/usr/bin/env python3
"""A stand-in for rasterminal in the parity runner's tests.

Reads a JSON config named by $FAKE_RASTERMINAL_CONFIG:

  {"log": PATH, "cameras": N, "level": NAME, "rules": [{"when": [[ARG, ...], ...], "model": TEXT,
   "exit": CODE, "stderr": TEXT, "pixels": [[INDEX, [R, G, B, A]], ...]}, ...]}

Each run appends its arguments and RASTERMINAL_CPU_ISA as one JSON line to the log. `--info`
prints `Cameras: N`. `--bench-json` prints the CPU backend's bench JSON with `level` (default
avx2) as its device. `--output PATH --size WxH` writes a mid-grey opaque PNG, changed by every
rule whose `when` sequences all appear in the arguments in order and whose `model` text is in
the last argument. A matching rule with `exit` prints `stderr` and exits with that code instead.
"""

import json
import os
import struct
import sys
import zlib

GREY = (128, 128, 128, 255)


def write_png(path, width, height, pixels):
    """Writes RGBA8 `pixels` (a flat list of 4-tuples) as a PNG."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(b"\0" + b"".join(bytes(p) for p in pixels[y * width:(y + 1) * width]) for y in range(height))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))
    with open(path, "wb") as f:
        f.write(png)


def contains(args, sequence):
    n = len(sequence)
    return any(args[i:i + n] == sequence for i in range(len(args) - n + 1))


def value_of(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def main():
    args = sys.argv[1:]
    with open(os.environ["FAKE_RASTERMINAL_CONFIG"]) as f:
        config = json.load(f)
    with open(config["log"], "a") as f:
        f.write(json.dumps({"args": args, "isa": os.environ.get("RASTERMINAL_CPU_ISA")}) + "\n")

    if "--info" in args:
        print(f"Cameras: {config.get('cameras', 0)}")
        return 0
    if "--bench-json" in args:
        print(json.dumps({"backend": "cpu", "device": config.get("level", "avx2"), "threads": 1},
                         separators=(",", ":")))
        return 0

    rules = [r for r in config.get("rules", [])
             if all(contains(args, seq) for seq in r.get("when", [])) and r.get("model", "") in args[-1]]
    for rule in rules:
        if "exit" in rule:
            print(rule.get("stderr", ""), file=sys.stderr)
            return rule["exit"]
    width, height = (int(v) for v in value_of(args, "--size").split("x"))
    pixels = [GREY] * (width * height)
    for rule in rules:
        for index, value in rule.get("pixels", []):
            pixels[index] = tuple(value)
    write_png(value_of(args, "--output"), width, height, pixels)
    return 0


if __name__ == "__main__":
    sys.exit(main())
