#!/usr/bin/env python3
"""Check the CPU backend's per-ISA objects for code that could run before dispatch (PLAN 5.10).

  check_isa_objects.py [--nm NM] [--objdump OBJDUMP] MANIFEST
  check_isa_objects.py --self-test [--cxx CXX] [--nm NM] [--objdump OBJDUMP]

MANIFEST lists one object per line as `LEVEL KIND PATH`, KIND being `raised` for a level whose
ISA is raised in its namespace (avx2) or `baseline`. CMake writes it as
cpu_isa_objects_<config>.txt in the build directory and runs the check in optimized builds.

Fails on:
- a weak symbol defined in a raised object outside its level's namespace. On ELF, inline functions
  and template instantiations are weak symbols in COMDAT groups, and the linker keeps one copy of
  each name for the whole program; a copy compiled for AVX2 that a baseline caller shares would
  crash a CPU without AVX2. A name that mentions the level's namespace anywhere, in a template
  argument too, cannot match a baseline name, so it passes.
- a static initializer (.init_array, .ctors, .CRT$XCU or similar entries) in any per-ISA object:
  it runs at program start, before dispatch.

The objects are compiled without LTO (CMakeLists.txt, rasterminal_cpu_isa), so they hold machine
code that nm and objdump read directly.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

WEAK = set("WwVvu")
INIT_SECTIONS = re.compile(r"^(\.init_array|\.preinit_array|\.ctors|\.CRT\$XC)")
SECTION = re.compile(r"^\s*\d+\s+(\S+)")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def weak_symbols(nm, obj):
    """(mangled, demangled) for every defined weak symbol, in symbol table order."""
    raw = run([nm, "--defined-only", "-p", obj]).splitlines()
    demangled = run([nm, "--defined-only", "-p", "-C", obj]).splitlines()
    out = []
    for line, pretty in zip(raw, demangled):
        parts = line.split(None, 2)
        pretty_parts = pretty.split(None, 2)
        if len(parts) == 3 and parts[1] in WEAK:
            out.append((parts[2], pretty_parts[2] if len(pretty_parts) == 3 else parts[2]))
    return out


def in_level(level, mangled, demangled):
    # Older demanglers give up on some C++20 names (constrained template parameters), so the
    # mangled spelling of the namespace counts too.
    return f"render::cpu::{level}::" in demangled or f"6render3cpu{len(level)}{level}" in mangled


def check_object(nm, objdump, level, kind, obj):
    errors = []
    for line in run([objdump, "-h", obj]).splitlines():
        m = SECTION.match(line)
        if m and INIT_SECTIONS.match(m.group(1)):
            errors.append(f"{obj}: static initializer section {m.group(1)} in the {level} level")
    if kind == "raised":
        for mangled, demangled in weak_symbols(nm, obj):
            if not in_level(level, mangled, demangled):
                errors.append(f"{obj}: weak symbol outside render::cpu::{level}: {demangled}")
    return errors


def check_manifest(nm, objdump, manifest):
    errors = []
    count = 0
    for line in Path(manifest).read_text().splitlines():
        if not line.strip():
            continue
        level, kind, obj = line.split(None, 2)
        errors += check_object(nm, objdump, level, kind, obj)
        count += 1
    if count == 0:
        errors.append(f"{manifest}: no objects listed")
    return errors, count


# Probes for the self-test. Unoptimized, so the inline functions stay out of line.
LEAK = """
inline int leaked_helper(int x) { return x * 3; }
namespace render::cpu::avx2
{
    inline int kept_helper(int x) { return x + 1; }
    int entry(int x) { return leaked_helper(x) + kept_helper(x); }
}
"""
INIT = """
int compute();
namespace render::cpu::avx2
{
    static int value = compute();
    int entry() { return value; }
}
int compute() { return 4; }
"""
CLEAN = """
namespace render::cpu::avx2
{
    inline int kept_helper(int x) { return x + 1; }
    int entry(int x) { return kept_helper(x); }
}
"""


def self_test(cxx, nm, objdump):
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        objs = {}
        for name, src in (("leak", LEAK), ("init", INIT), ("clean", CLEAN)):
            cpp = Path(tmp) / f"{name}.cpp"
            cpp.write_text(src)
            obj = Path(tmp) / f"{name}.o"
            run([cxx, "-std=c++20", "-O0", "-fno-exceptions", "-c", str(cpp), "-o", str(obj)])
            objs[name] = str(obj)
        leak = check_object(nm, objdump, "avx2", "raised", objs["leak"])
        if not any("leaked_helper" in e for e in leak):
            failures.append("missed the weak symbol leaked_helper")
        if any("kept_helper" in e for e in leak):
            failures.append("flagged kept_helper, which is inside the namespace")
        if not check_object(nm, objdump, "avx2", "raised", objs["init"]):
            failures.append("missed the static initializer")
        if check_object(nm, objdump, "avx2", "baseline", objs["leak"]):
            failures.append("checked weak symbols of a baseline object")
        clean = check_object(nm, objdump, "avx2", "raised", objs["clean"])
        if clean:
            failures.append("rejected a clean object: " + "; ".join(clean))
    for f in failures:
        print(f)
    print("self-test " + ("failed" if failures else "passed"))
    return 1 if failures else 0


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--nm", default="nm")
    p.add_argument("--objdump", default="objdump")
    p.add_argument("--cxx", default="c++")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("manifest", nargs="?")
    args = p.parse_args(argv[1:])
    if args.self_test:
        return self_test(args.cxx, args.nm, args.objdump)
    if not args.manifest:
        p.error("a manifest is required")
    errors, count = check_manifest(args.nm, args.objdump, args.manifest)
    for e in errors:
        print(e)
    print(f"checked {count} per-ISA objects")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
