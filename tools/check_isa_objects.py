#!/usr/bin/env python3
"""Check the CPU backend's per-ISA objects for code that could run before dispatch.

  check_isa_objects.py [--nm NM] [--objdump OBJDUMP] MANIFEST
  check_isa_objects.py --self-test [--cxx CXX] [--nm NM] [--objdump OBJDUMP]

MANIFEST lists one object per line as `LEVEL KIND PATH`, KIND being `raised` for a level whose
ISA is raised in its namespace (avx2) or `baseline`. CMake writes it as
cpu_isa_objects_<config>.txt in the build directory and runs the check in optimized builds.

Fails on:
- a weak symbol defined in a raised object outside its level's namespace. Inline functions and
  template instantiations are weak symbols (in COMDAT groups on ELF, weak definitions on Mach-O,
  COMDAT sections on COFF), and the linker keeps one copy of each name for the whole program; a copy
  compiled for AVX2 that a baseline caller shares would crash a CPU without AVX2. A name that
  mentions the level's namespace anywhere, in a template argument too, cannot match a baseline
  name, so it passes. So do the constants that COFF compilers name after their contents.
- a static initializer (.init_array, .ctors, __mod_init_func, __init_offsets, .CRT$XCU or similar
  entries) in any per-ISA object:
  it runs at program start, before dispatch.
- a reference from any per-ISA object to a C++ function or object defined elsewhere, other than
  the standard library, operator new and delete, and its own level's namespace. Such code
  is built with the program's fast math at the baseline ISA, so levels could differ in more than speed.
  C library functions are unmangled and pass.

The objects are compiled without LTO (CMakeLists.txt, rasterminal_cpu_isa), so they hold machine
code that nm and objdump read directly, as ELF, Mach-O or COFF.
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

WEAK = set("WwVvu")
INIT_SECTIONS = re.compile(r"^(\.init_array|\.preinit_array|\.ctors|__mod_init_func|__init_offsets|\.CRT\$XC)")
SECTION = re.compile(r"^\s*\d+\s+(\S+)")
COFF_FORMAT = re.compile(r"file format (?:coff|pe)-")
COFF_SYMBOL = re.compile(r"^\[\s*\d+\]\(sec\s+(-?\d+)\)\(fl \w+\)\(ty\s+\w+\)\(scl\s+(\d+)\) \(nx \d+\) \w+ (.*)$")
COFF_COMDAT = re.compile(r"^AUX scnlen .* comdat (\d+)$")
COFF_EXTERNAL = 2
COFF_NO_DUPLICATES = 1
# Floating-point and vector constants, string literals and MinGW's pointers to imported data. The
# name states the contents, so the copies are the same whichever object they come from. So are those
# of the flag Microsoft's <wchar.h> defines in every object that includes it.
COFF_CONSTANT = re.compile(r"^(__(real|xmm|ymm|zmm)@|\?\?_C@_|\.refptr\.|_Avx2WmemEnabledWeakValue$)")
CALLING_CONVENTIONS = ("__cdecl ", "__vectorcall ", "__thiscall ", "__stdcall ", "__fastcall ")
MACHO_MAGIC = (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe")


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout


def is_macho(obj):
    with open(obj, "rb") as f:
        return f.read(4) in MACHO_MAGIC


def mangled_name(macho, name):
    # Mach-O puts an underscore in front of every symbol name.
    return name[1:] if macho and name.startswith("_") else name


def coff_shared_symbols(objdump, obj):
    """The names in a COFF object that the linker merges with other objects' copies, or None for
    another format. They are the external symbols of COMDAT sections that allow duplicates."""
    lines = run([objdump, "-t", obj]).splitlines()
    if not any(COFF_FORMAT.search(line) for line in lines[:3]):
        return None
    comdat = {}
    symbols = []
    section = None
    for line in lines:
        if m := COFF_SYMBOL.match(line):
            section = m.group(1)
            symbols.append((section, int(m.group(2)), m.group(3)))
        elif (m := COFF_COMDAT.match(line)) and int(m.group(1)) != 0:
            comdat[section] = int(m.group(1))
    return {name for section, storage, name in symbols
            if storage == COFF_EXTERNAL and comdat.get(section, COFF_NO_DUPLICATES) != COFF_NO_DUPLICATES
            and not COFF_CONSTANT.match(name)}


def weak_symbols(nm, objdump, obj):
    """(mangled, demangled) for every defined weak symbol, in symbol table order."""
    raw = run([nm, "--defined-only", "-p", obj]).splitlines()
    demangled = run([nm, "--defined-only", "-p", "-C", obj]).splitlines()
    macho = is_macho(obj)
    shared = coff_shared_symbols(objdump, obj)
    # nm marks no Mach-O symbol weak in its type letter; the darwin format lists the attribute.
    darwin = run([nm, "--defined-only", "-p", "-m", obj]).splitlines() if macho else raw
    out = []
    for line, pretty, attributes in zip(raw, demangled, darwin):
        parts = line.split(None, 2)
        pretty_parts = pretty.split(None, 2)
        if len(parts) != 3:
            continue
        if shared is not None:
            weak = parts[2] in shared
        else:
            weak = "weak" in attributes.split()[:-1] if macho else parts[1] in WEAK
        if weak:
            out.append((mangled_name(macho, parts[2]), pretty_parts[2] if len(pretty_parts) == 3 else parts[2]))
    return out


def undefined_symbols(nm, obj):
    """(mangled, demangled) for every undefined symbol, in symbol table order."""
    raw = run([nm, "--undefined-only", "-p", obj]).splitlines()
    demangled = run([nm, "--undefined-only", "-p", "-C", obj]).splitlines()
    macho = is_macho(obj)
    out = []
    for line, pretty in zip(raw, demangled):
        name = line.split()[-1]
        out.append((mangled_name(macho, name), pretty.split(None, 1)[-1].strip()))
    return out


ALLOWED_OUTSIDE = ("std::", "operator new", "operator delete", "__gnu_cxx::", "typeinfo for std::",
                   "vtable for std::")


def unqualified_microsoft_name(demangled):
    """A demangled Microsoft name without the access, return type and calling convention before it."""
    depth = 0
    start = 0
    for i, c in enumerate(demangled):
        if c in "<(":
            depth += 1
        elif c in ">)":
            depth -= 1
        elif depth == 0:
            for convention in CALLING_CONVENTIONS:
                if demangled.startswith(convention, i):
                    return demangled[i + len(convention):]
            if c == " ":
                start = i + 1
    return demangled[start:]


def outside_reference(level, mangled, demangled):
    """True for a C++ name defined outside the level that these objects must not use."""
    if mangled.startswith("?"):
        demangled = unqualified_microsoft_name(demangled)
    elif not mangled.startswith(("_Z", "__Z")):  # 32-bit MinGW adds an underscore
        return False
    return not demangled.startswith(ALLOWED_OUTSIDE) and not in_level(level, mangled, demangled)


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
    for mangled, demangled in undefined_symbols(nm, obj):
        if outside_reference(level, mangled, demangled):
            errors.append(f"{obj}: reference to {demangled}, defined outside the {level} level")
    if kind == "raised":
        for mangled, demangled in weak_symbols(nm, objdump, obj):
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
CALL = """
#include <cstring>
#include <vector>
namespace prep
{
    float outside(float x);
}
namespace render::cpu::avx2
{
    float entry(float x, void *a, const void *b) { std::memcpy(a, b, 4); return prep::outside(x); }
    int size(const std::vector<int> &v) { return static_cast<int>(v.size()); }
}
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
        for name, src in (("leak", LEAK), ("init", INIT), ("call", CALL), ("clean", CLEAN)):
            cpp = Path(tmp) / f"{name}.cpp"
            cpp.write_text(src)
            obj = Path(tmp) / f"{name}.o"
            if Path(cxx).stem == "clang-cl":
                run([cxx, "/nologo", "/std:c++20", "/Od", "/c", str(cpp), f"/Fo{obj}"])
            else:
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
        call = check_object(nm, objdump, "avx2", "baseline", objs["call"])
        if not any("prep::outside" in e for e in call):
            failures.append("missed the call to prep::outside")
        if any("memcpy" in e or "std::" in e for e in call):
            failures.append("flagged a C library or standard library reference: " + "; ".join(call))
        clean = check_object(nm, objdump, "avx2", "raised", objs["clean"])
        if clean:
            failures.append("rejected a clean object: " + "; ".join(clean))
    for demangled, want in (("public: int __cdecl std::vector<int>::size(void) const",
                             "std::vector<int>::size(void) const"),
                            ("void * __cdecl operator new(unsigned __int64)", "operator new(unsigned __int64)"),
                            ("int const prep::table", "prep::table")):
        if unqualified_microsoft_name(demangled) != want:
            failures.append(f"read {unqualified_microsoft_name(demangled)} from {demangled}")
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
