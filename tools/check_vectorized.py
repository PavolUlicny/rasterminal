#!/usr/bin/env python3
"""Require packed AVX instructions in the AVX2 variants of the CPU backend's hot functions.

  check_vectorized.py BINARY

Release builds link with LTO, so object files hold compiler IR rather than machine code; the check
disassembles the linked binary instead. Each entry in HOT names a demangled function by regular
expression. Every function matching it must contain at least MIN_PACKED packed single-precision
or integer AVX instructions on ymm registers, and every entry must match at least one function, so
a renamed or fully inlined kernel fails the check instead of passing it silently. Mark listed kernels
noinline so they keep a symbol. Kernels a level's table exports keep one anyway. Developer builds
(-march=native) compile the native level instead of avx2, and are checked the same way.
"""

import re
import shutil
import subprocess
import sys

# (demangled name regex, why it must vectorize)
HOT = [
    (r"^render::cpu::(avx2|native)::transform_triangles\(",
     "the front end transforms, projects and snaps eight vertices at a time"),
    (r"^render::cpu::(avx2|native)::setup_triangles\(",
     "the front end rejects and classifies eight triangles at a time"),
    (r"^render::cpu::(avx2|native)::raster_tile\(",
     "the tile raster tests and writes eight pixels at a time"),
    (r"^render::cpu::(avx2|native)::shade_tile\(",
     "shading reconstructs, samples and lights eight pixels at a time"),
    (r"^render::cpu::(avx2|native)::composite_tile\(",
     "the composite tone-maps and encodes eight pixels at a time"),
]

MIN_PACKED = 4
# Integer kernels such as the triangle setup compare through AVX-512 mask registers on the native
# level, which leaves them few single-precision instructions. Moves, broadcasts and zeroing do not
# count: a scalar kernel still clears and copies its arrays through ymm registers.
PACKED = re.compile(r"\bv(?!p?(mask)?mov|pbroadcast)(\w+ps|p\w+)\b.*%ymm")
ZEROING = re.compile(r"\bv(p?xor\w*)\s+(%ymm\d+),\2,\2\b")
FUNC = re.compile(r"^[0-9a-f]+ <(.+)>:$")
# GCC moves a function's unlikely paths into a separate .cold part, which runs scalar by design.
COLD = re.compile(r"\[clone \.cold(\.\d+)?\]$")


def functions(binary):
    out = subprocess.run(["objdump", "-d", "-C", "--no-show-raw-insn", binary],
                         capture_output=True, text=True, check=True).stdout
    current = None
    bodies = {}
    for line in out.splitlines():
        m = FUNC.match(line)
        if m:
            current = m.group(1)
            bodies[current] = 0
        elif current is not None and PACKED.search(line) and not ZEROING.search(line):
            bodies[current] += 1
    return bodies


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[2].strip())
        return 2
    if shutil.which("objdump") is None:
        print("objdump not found")
        return 2
    bodies = functions(argv[1])
    errors = []
    for pattern, why in HOT:
        rx = re.compile(pattern)
        matched = {name: n for name, n in bodies.items() if rx.search(name) and not COLD.search(name)}
        if not matched:
            errors.append(f"{pattern}: no function matches ({why})")
        for name, n in matched.items():
            if n < MIN_PACKED:
                errors.append(f"{name}: {n} packed ymm instructions, need {MIN_PACKED} ({why})")
    for e in errors:
        print(e)
    print(f"checked {len(HOT)} entries")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
