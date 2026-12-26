#!/usr/bin/env python3
"""Require packed instructions in the vector variants of the CPU backend's hot functions, and in
the hot loops of code built for the baseline ISA.

  check_vectorized.py BINARY

Release builds link with LTO, so object files hold compiler IR rather than machine code; the check
disassembles the linked binary instead. Each entry in HOT names a demangled function by regular
expression. Every function matching it must contain at least MIN_PACKED packed instructions: on
x86-64, single-precision or integer AVX instructions on ymm registers in the AVX2 level; on arm64,
NEON instructions on full 128-bit registers in the NEON level. Every entry must match at least
one function, so a renamed or fully inlined kernel fails the check instead of passing it silently.
Mark listed kernels noinline so they keep a symbol. Kernels a level's table exports keep one
anyway. The functions in SPLIT keep their loops in functions of their own, which one compiler inlines and
another does not, so theirs count along. Developer builds (-march=native) have the best level alone, and
are checked the same way. BASELINE functions build for the target's baseline (SSE2 in portable x86-64
builds, AVX2 or wider with -march=native, NEON on arm64), so they count packed single-precision
arithmetic on any register width.
"""

import re
import shutil
import subprocess
import sys

# The levels whose vectors fill a register the check counts: 32 bytes on x86-64, 16 on arm64.
LEVEL = "N_(?:AVX2|NEON_WITHOUT_AES)"

# (demangled name regex, why it must vectorize)
HOT = [
    (rf"^render::cpu::{LEVEL}::transform_triangles\(",
     "the front end transforms, projects and snaps eight vertices at a time"),
    (rf"^render::cpu::{LEVEL}::setup_triangles\(",
     "the front end rejects and classifies eight triangles at a time"),
    (rf"^void render::cpu::{LEVEL}::\(anonymous namespace\)::bin_kind<",
     "the front end clips and bins eight points or segments at a time"),
    (rf"^render::cpu::{LEVEL}::raster_tile\(",
     "the tile raster tests and writes eight pixels at a time"),
    (rf"^void render::cpu::{LEVEL}::\(anonymous namespace\)::raster_element<",
     "points and segments cover and depth-test eight pixels at a time"),
    (rf"^render::cpu::{LEVEL}::pbr_tile\(",
     "shading reconstructs, samples and lights eight pixels at a time"),
    (rf"^void render::cpu::{LEVEL}::\(anonymous namespace\)::solid_rows<",
     "the Solid style shades eight pixels at a time"),
    (rf"^render::cpu::{LEVEL}::unlit_tile\(",
     "the Unlit style shades eight pixels at a time"),
    (rf"^void render::cpu::{LEVEL}::\(anonymous namespace\)::fragment_runs<",
     "transparent fragments shade eight at a time"),
    (rf"^void render::cpu::{LEVEL}::\(anonymous namespace\)::material_rows<",
     "the inspection views shade eight pixels at a time"),
    (rf"^render::cpu::{LEVEL}::overlay_tile\(",
     "edges and the back-face highlight cover eight pixels at a time"),
    (rf"^void render::cpu::{LEVEL}::\(anonymous namespace\)::composite<true>\(",
     "the composite tone-maps and encodes eight pixels at a time"),
    (rf"^void render::cpu::{LEVEL}::\(anonymous namespace\)::composite<false>\(",
     "the composite tone-maps eight samples at a time"),
    (rf"^render::cpu::{LEVEL}::average_tile\(",
     "the supersample average sums and encodes eight output pixels' blocks at a time"),
    (rf"^render::cpu::{LEVEL}::average_seam\(",
     "the seam average sums and encodes eight blocks along a seam at a time"),
    (rf"^render::cpu::{LEVEL}::fxaa_tile\(",
     "FXAA filters eight output pixels of a row at a time"),
    (rf"^render::cpu::{LEVEL}::fill_word_tables\(",
     "the word tables check eight floats around each boundary at a time"),
    (rf"^render::cpu::{LEVEL}::ao_prepass_tile\(",
     "the ambient occlusion prepass interpolates and encodes eight normals at a time"),
    (rf"^render::cpu::{LEVEL}::ao_tile\(",
     "ambient occlusion marches the slices of eight pixels at a time"),
    (rf"^render::cpu::{LEVEL}::ao_denoise_tile\(",
     "the ambient occlusion denoise weighs eight pixels' neighbors at a time"),
    (rf"^render::cpu::{LEVEL}::raster_depth_tile\(",
     "the shadow maps' raster tests and writes eight texels at a time"),
    (rf"^render::cpu::{LEVEL}::raster_blend_tile\(",
     "the transparent raster tests eight pixels at a time"),
    (rf"^bool render::cpu::{LEVEL}::\(anonymous namespace\)::resolve<",
     "the transparent resolve sorts and composites eight pixels at a time"),
    (rf"^render::cpu::{LEVEL}::\(anonymous namespace\)::fill_matcap\(",
     "the matcap table evaluates eight texels at a time"),
    (rf"^render::cpu::{LEVEL}::store_backdrop\(",
     "the backdrop resolve packs eight pixels' radiance and transmittance at a time"),
    (rf"^render::cpu::{LEVEL}::backdrop_mip_rows\(",
     "the backdrop's mips filter eight texels at a time"),
]

# The same, for functions that count with those of their level they call.
SPLIT = [
    (rf"^render::cpu::{LEVEL}::post::exact_word\(",
     "FXAA's words outside its tables encode eight pixels at a time"),
    (rf"^render::cpu::{LEVEL}::shading::load_corners\(",
     "shading sets up the triangles of eight pixels at a time"),
    (rf"^render::cpu::{LEVEL}::wire_tile\(",
     "the Wireframe style's lines cover and composite eight pixels at a time"),
]

# (demangled name regex, why it must vectorize), for code outside the per-ISA objects.
BASELINE = [
    (r"^prep::add_bordered\(",
     "the environment prefilter reads eight bordered cube texels at a time"),
]

MIN_PACKED = 4
# Integer kernels such as the triangle setup compare through AVX-512 mask registers in builds for a
# machine that has them, which leaves them few single-precision instructions. Moves, broadcasts and zeroing do not
# count: a scalar kernel still clears and copies its arrays through ymm registers.
X86_PACKED = re.compile(r"\bv(?!p?(mask)?mov|pbroadcast)(\w+ps|p\w+)\b.*%ymm")
X86_ARITHMETIC = re.compile(r"\bv?(add|sub|mul|div|min|max|sqrt|fn?m(add|sub)\d*)ps\b")
X86_ZEROING = re.compile(r"\bv(p?xor\w*)\s+(%ymm\d+),\s*\2,\s*\2\b")
# NEON instructions name a full-width arrangement on the operands in ELF output (fadd v0.4s,
# v1.4s, v2.4s) and on the mnemonic in Mach-O output (fadd.4s v0, v1, v2). Moves, broadcasts,
# immediates, loads, stores and zeroing do not count, for the same reason as on x86-64.
ARM_PACKED = re.compile(r"^(?!(mov|movi|mvni|dup|ins|umov|fmov|ld\dr?|st\d)[.\s])\w+"
                        r"(\.(4s|2d|8h|16b)\s|\s.*\bv\d+\.(4s|2d|8h|16b)\b)")
ARM_ZEROING = re.compile(r"^eor(\.16b)?\s+(v\d+)\b(\.16b)?,\s*\2\b(\.16b)?,\s*\2\b")
ARM_ARITHMETIC = re.compile(r"^f(add|sub|mul|div|min|max|minnm|maxnm|sqrt|mla|mls)(\.4s\s|\s+v\d+\.4s\b)")
ARM_FORMAT = re.compile(r"file format (elf64-littleaarch64|mach-o arm64)\b")
# Instruction lines start with the address and a colon.
INSTRUCTION = re.compile(r"^\s*[0-9a-f]+:\s*(.*)$")
FUNC = re.compile(r"^[0-9a-f]+ <(.+)>:$")
CALL = re.compile(r"^(?:callq?|jmpq?|bl|b)\s+(?:0x)?[0-9a-f]+ <(.+)>$")
OF_LEVEL = re.compile(rf"\brender::cpu::({LEVEL})::")
# GCC moves a function's unlikely paths into a separate .cold part, which runs scalar by design.
COLD = re.compile(r"\[clone \.cold(\.\d+)?\]$")


def functions(binary):
    out = subprocess.run(["objdump", "-d", "-C", "--no-show-raw-insn", binary],
                         capture_output=True, text=True, check=True).stdout
    arm = ARM_FORMAT.search(out) is not None
    current = None
    packed = {}
    arithmetic = {}
    calls = {}
    for line in out.splitlines():
        m = FUNC.match(line)
        if m:
            current = m.group(1)
            packed[current] = 0
            arithmetic[current] = 0
            calls[current] = set()
            continue
        m = INSTRUCTION.match(line)
        if current is None or not m:
            continue
        insn = m.group(1)
        call = CALL.match(insn)
        if call and call.group(1) != current:
            calls[current].add(call.group(1))
        if arm:
            packed[current] += bool(ARM_PACKED.search(insn) and not ARM_ZEROING.search(insn))
            arithmetic[current] += bool(ARM_ARITHMETIC.search(insn))
        else:
            packed[current] += bool(X86_PACKED.search(insn) and not X86_ZEROING.search(insn))
            arithmetic[current] += bool(X86_ARITHMETIC.search(insn))
    with_callees = {}
    for name, n in packed.items():
        level = OF_LEVEL.search(name)
        same = {c for c in calls[name] if level and f"render::cpu::{level.group(1)}::" in c}
        with_callees[name] = n + sum(packed.get(c, 0) for c in same)
    return packed, with_callees, arithmetic


def check(bodies, entries, unit, errors):
    for pattern, why in entries:
        rx = re.compile(pattern)
        matched = {name: n for name, n in bodies.items() if rx.search(name) and not COLD.search(name)}
        if not matched:
            errors.append(f"{pattern}: no function matches ({why})")
        for name, n in matched.items():
            if n < MIN_PACKED:
                errors.append(f"{name}: {n} {unit}, need {MIN_PACKED} ({why})")


def main(argv):
    if len(argv) != 2:
        print("usage: check_vectorized.py BINARY")
        return 2
    if shutil.which("objdump") is None:
        print("objdump not found")
        return 2
    packed, with_callees, arithmetic = functions(argv[1])
    errors = []
    check(packed, HOT, "packed vector instructions", errors)
    check(with_callees, SPLIT, "packed vector instructions", errors)
    check(arithmetic, BASELINE, "packed single-precision arithmetic instructions", errors)
    for e in errors:
        print(e)
    print(f"checked {len(HOT) + len(SPLIT) + len(BASELINE)} entries")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
