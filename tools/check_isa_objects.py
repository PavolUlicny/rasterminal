#!/usr/bin/env python3
"""Check the CPU backend's per-ISA objects for code that could run before dispatch.

  check_isa_objects.py [--nm NM] [--objdump OBJDUMP] MANIFEST
  check_isa_objects.py --self-test [--cxx CXX] [--nm NM] [--objdump OBJDUMP]

MANIFEST lists one object per line. CMake writes it as cpu_isa_objects_<config>.txt in the build
directory and runs the check in optimized builds. An object holds the code of every CPU level the build
has, each in a namespace of its own, render::cpu::N_<LEVEL> (src/render/cpu/simd/begin.h). Next to them is
the code that picks a level, which every CPU runs.

Fails on:
- a weak symbol outside the levels' namespaces and hwy. Inline functions and template instantiations
  are weak symbols (in COMDAT groups on ELF, weak definitions on Mach-O, COMDAT sections on COFF), and
  the linker keeps one copy of each name for the whole program; a copy compiled for AVX2 that a
  baseline caller shares would crash a CPU without AVX2. A name that mentions a level's namespace
  anywhere, in a template argument too, cannot match a baseline name, so it passes. So do the constants
  that COFF compilers name after their contents.
- on x86, an AVX instruction in a function whose name does not mention the AVX2 level, or an SSE3 to
  SSE4.2 one in a function that mentions neither that level nor SSE4. Where the compiler's flags allow
  such instructions everywhere, the object has no lower level and nothing is wrong with them.
- a static initializer (.init_array, .ctors, __mod_init_func, __init_offsets, .CRT$XCU or similar
  entries): it runs at program start, before dispatch.
- a reference to a C++ function or object defined elsewhere, other than the standard library, Highway's
  dispatch and the levels' namespaces. Such code is built with the program's fast math at the baseline
  ISA, so levels could differ in more than speed.
- thread-local storage, and calls that allocate or free memory. Kernels work in storage their caller
  hands them.

The objects are compiled without LTO (cmake/cpu_levels.cmake, rasterminal_cpu_isa), so they hold machine
code that nm and objdump read directly, as ELF, Mach-O or COFF.
"""

import argparse
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WEAK = set("WwVvu")
INIT_SECTIONS = re.compile(r"^(\.init_array|\.preinit_array|\.ctors|__mod_init_func|__init_offsets|\.CRT\$XC)")
THREAD_SECTIONS = re.compile(r"^(\.tbss|\.tdata|\.tls\b|__thread_(vars|data|bss))")
SECTION = re.compile(r"^\s*\d+\s+(\S+)")
COFF_FORMAT = re.compile(r"file format (?:coff|pe)-")
COFF_SYMBOL = re.compile(r"^\[\s*\d+\]\(sec\s+(-?\d+)\)\(fl \w+\)\(ty\s+\w+\)\(scl\s+(\d+)\) \(nx \d+\) \w+ (.*)$")
COFF_COMDAT = re.compile(r"^AUX scnlen .* comdat (\d+)$")
COFF_EXTERNAL = 2
COFF_NO_DUPLICATES = 1
# Floating-point and vector constants, string literals and MinGW's pointers to imported data. The
# name states the contents, so the copies are the same whichever object they come from. So are those
# of the flag Microsoft's <wchar.h> defines in every object that includes it.
COFF_CONSTANT = re.compile(r"^(__(real|xmm|ymm|zmm)@|\?\?_C@_|\.refptr\.|_{1,2}Avx2WmemEnabledWeakValue$)")
# Microsoft's <ostream>, which Highway includes, defines the ids of two locale facets and their
# initializers in every object when the C++ runtime is static. They are baseline code.
COFF_LOCALE_ID = "static class std::locale::id std::"
CALLING_CONVENTIONS = ("__cdecl ", "__vectorcall ", "__thiscall ", "__stdcall ", "__fastcall ")
# The x86 levels a mangled name mentions, and the namespace of any level, demangled or in either mangling.
X86_LEVEL = re.compile(r"N_(SSE2|SSE4|AVX2)")
IN_LEVEL = re.compile(r"\b(render::cpu|hwy)::N_[A-Z]|6render3cpu\d+N_[A-Z]|3hwy\d+N_[A-Z]|@N_[A-Z]\w*@(cpu@render|hwy)@")
HIGHWAY = re.compile(r"\bhwy::|3hwy\d|@hwy@@")
ALLOCATION = re.compile(r"^_*(malloc|calloc|realloc|free|aligned_alloc|posix_memalign|_aligned_(malloc|free)|Zn[wa]\w+|Zd[la]\w+)$"
                        r"|^\?\?(2|3|_U|_V)@")
THREAD_REFERENCE = re.compile(r"^_*(tls_get_addr|emutls_get_address|tlv_bootstrap|tls_index|ZTW\w+)$")
X86_FORMAT = re.compile(r"file format \S*(x86-64|i386|x86_64)")
# Not the local labels that GCC leaves in 32-bit objects inside functions.
FUNCTION = re.compile(r"^[0-9a-f]+ <(?!\.L\d)(.+)>:$")
INSTRUCTION = re.compile(r"^\s*[0-9a-f]+:\s+([a-z]\w*)")
# Not the system instructions that start with v, such as verr and vmcall.
AVX = re.compile(r"^v(?!err|erw|mcall|mlaunch|mresume|mread|mwrite|mxo|mptr|mclear|mfunc|mrun|mload|msave|mmcall|mgexit)")
SSE4 = re.compile(r"^(p?blend\w*|round[ps][sd]|pmulld|pmuldq|p(min|max)(sb|sd|uw|ud)|pextr[bdq]|pinsr[bdq]|insertps|extractps|"
                  r"ptest|dpp[sd]|pmov[sz]x\w+|pcmpeqq|pcmpgtq|packusdw|mpsadbw|phminposuw|movntdqa|pshufb|palignr|"
                  r"pabs[bwd]|psign[bwd]|ph(add|sub)s?[wd]|pmaddubsw|pmulhrsw|h(add|sub)p[sd]|addsubp[sd]|"
                  r"movs[hl]dup|movddup|lddqu|popcnt[wlq]?|crc32\w*)$")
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
        # LLVM's nm prints the bare name, GNU's a U before it.
        out.append((mangled_name(macho, name), re.sub(r"^\s*U\s+", "", pretty).strip()))
    return out


ALLOWED_OUTSIDE = ("std::", "hwy::", "__gnu_cxx::", "typeinfo for std::", "vtable for std::")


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


def in_level(mangled, demangled):
    # Older demanglers give up on some C++20 names (constrained template parameters), so the
    # mangled spelling of the namespace counts too.
    return IN_LEVEL.search(demangled) is not None or IN_LEVEL.search(mangled) is not None


def outside_reference(mangled, demangled):
    """True for a C++ name defined outside the levels that these objects must not use."""
    if mangled.startswith("?"):
        demangled = unqualified_microsoft_name(demangled)
    elif not mangled.startswith(("_Z", "__Z")):  # 32-bit MinGW adds an underscore
        return False
    return not demangled.startswith(ALLOWED_OUTSIDE) and not in_level(mangled, demangled)


def raised_instructions(text):
    """One message per x86 function in objdump -d output whose code its name does not allow."""
    # Apple's compilers target SSE4.1 everywhere.
    macho = "file format mach-o" in text.lower()
    found = {}
    functions = set()
    name = None
    for line in text.splitlines():
        if m := FUNCTION.match(line):
            name = m.group(1)
            functions.add(name)
        elif (m := INSTRUCTION.match(line)) and name is not None:
            if AVX.match(m.group(1)):
                found.setdefault((name, "AVX2"), m.group(1))
            elif SSE4.match(m.group(1)) and not macho:
                found.setdefault((name, "SSE4"), m.group(1))
    levels = {level for f in functions for level in X86_LEVEL.findall(f)}
    allowed_everywhere = set()
    if "SSE2" not in levels:
        allowed_everywhere.add("SSE4")
        if "SSE4" not in levels:
            allowed_everywhere.add("AVX2")
    out = []
    for (function, level), mnemonic in found.items():
        named = X86_LEVEL.findall(function)
        # The linker label at the start of a Mach-O section hides the function's own name.
        if level in allowed_everywhere or "AVX2" in named or level in named or function.startswith("ltmp"):
            continue
        out.append(f"{mnemonic}, an instruction of {level}, in {function}")
    return out


def check_object(nm, objdump, obj):
    errors = []
    headers = run([objdump, "-h", obj])
    weak = weak_symbols(nm, objdump, obj)
    # Each of the initializers has a section entry of its own.
    allowed_initializers = sum(mangled.startswith("??__E") and COFF_LOCALE_ID in demangled for mangled, demangled in weak)
    for line in headers.splitlines():
        m = SECTION.match(line)
        if m and INIT_SECTIONS.match(m.group(1)):
            if allowed_initializers > 0:
                allowed_initializers -= 1
                continue
            errors.append(f"{obj}: static initializer section {m.group(1)}")
        if m and THREAD_SECTIONS.match(m.group(1)):
            errors.append(f"{obj}: thread-local section {m.group(1)}")
    for mangled, demangled in undefined_symbols(nm, obj):
        if ALLOCATION.match(mangled):
            errors.append(f"{obj}: reference to {demangled}: per-ISA code must not allocate")
        elif THREAD_REFERENCE.match(mangled):
            errors.append(f"{obj}: reference to {demangled}: per-ISA code must not use thread-local storage")
        elif outside_reference(mangled, demangled):
            errors.append(f"{obj}: reference to {demangled}, defined outside the levels")
    for mangled, demangled in weak:
        # Highway's own functions outside a level compile at the baseline; raised_instructions
        # checks that they do.
        if not in_level(mangled, demangled) and not HIGHWAY.search(demangled) and not HIGHWAY.search(mangled) \
                and COFF_LOCALE_ID not in demangled:
            errors.append(f"{obj}: weak symbol outside the levels' namespaces: {demangled}")
    if X86_FORMAT.search(headers):
        errors += [f"{obj}: {e}" for e in raised_instructions(run([objdump, "-d", "--no-show-raw-insn", obj]))]
    return errors


def check_manifest(nm, objdump, manifest):
    objects = []
    for line in Path(manifest).read_text().splitlines():
        if not line.strip():
            continue
        objects.append(line.strip())
    if not objects:
        return [f"{manifest}: no objects listed"], 0
    # Each object is a few seconds of objdump, which runs outside the interpreter.
    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        checked = pool.map(lambda obj: check_object(nm, objdump, obj), objects)
        return [e for errors in checked for e in errors], len(objects)


# Probes for the self-test. Unoptimized, so the inline functions stay out of line.
LEAK = """
inline int leaked_helper(int x) { return x * 3; }
namespace render::cpu::N_AVX2
{
    inline int kept_helper(int x) { return x + 1; }
    int entry(int x) { return leaked_helper(x) + kept_helper(x); }
}
"""
INIT = """
int compute();
namespace render::cpu::N_AVX2
{
    static int value = compute();
    int entry() { return value; }
}
int compute() { return 4; }
"""
CALL = """
#include <cstring>
#include <exception>
namespace prep
{
    float outside(float x);
}
namespace render::cpu::N_AVX2
{
    float entry(float x, void *a, const void *b) { std::memcpy(a, b, 4); return prep::outside(x); }
    void stop() { std::terminate(); }
}
"""
THREAD = """
namespace render::cpu::N_AVX2
{
    thread_local int calls = 0;
    int entry() { return ++calls; }
}
"""
ALLOCATE = """
namespace render::cpu::N_AVX2
{
    int *entry() { return new int(3); }
}
"""
CLEAN = """
#include <ostream>
namespace hwy
{
    template <int N> int dispatch(int x) { return x + N; }
}
namespace render::cpu
{
    int choose(int x) { return hwy::dispatch<2>(x); }
}
namespace render::cpu::N_AVX2
{
    inline int kept_helper(int x) { return x + 1; }
    int entry(int x) { return kept_helper(x); }
}
"""

# Function labels and the instructions that decide the verdict, as GNU objdump prints them.
RAISED = """
0000000000000000 <_ZN6render3cpu6N_SSE25entryEv>:
   0:	addps  %xmm1,%xmm0
   3:	roundps $0x1,%xmm0,%xmm0
0000000000000010 <_ZN6render3cpu6N_SSE45entryEv>:
  10:	roundps $0x1,%xmm0,%xmm0
0000000000000020 <_ZN6render3cpu6N_AVX25entryEv>:
  20:	vaddps %ymm1,%ymm0,%ymm0
  24:	vroundps $0x1,%xmm0,%xmm0
00000028 <.L142>:
  28:	vaddps %ymm1,%ymm0,%ymm0
0000000000000030 <_Z6helperv>:
  30:	vaddps %ymm1,%ymm0,%ymm0
0000000000000038 <_ZN3hwy5ScaleILi1EEEff>:
  38:	vmulss %xmm0,%xmm0,%xmm0
000000000000003c <_Z4systv>:
  3c:	vmcall
0000000000000040 <?entry@N_AVX2@cpu@render@@YAXXZ>:
  40:	vaddps %ymm1,%ymm0,%ymm0
"""


def self_test(cxx, nm, objdump):
    failures = []
    with tempfile.TemporaryDirectory() as tmp:
        objs = {}
        for name, src in (("leak", LEAK), ("init", INIT), ("call", CALL), ("thread", THREAD),
                          ("allocate", ALLOCATE), ("clean", CLEAN)):
            cpp = Path(tmp) / f"{name}.cpp"
            cpp.write_text(src)
            obj = Path(tmp) / f"{name}.o"
            if Path(cxx).stem == "clang-cl":
                run([cxx, "/nologo", "/std:c++20", "/Od", "/c", str(cpp), f"/Fo{obj}"])
            else:
                run([cxx, "-std=c++20", "-O0", "-fno-exceptions", "-c", str(cpp), "-o", str(obj)])
            objs[name] = str(obj)
        found = {name: check_object(nm, objdump, obj) for name, obj in objs.items()}
    for name, want in (("leak", "leaked_helper"), ("init", "static initializer"), ("call", "prep::outside"),
                       ("thread", "thread-local"), ("allocate", "must not allocate")):
        if not any(want in e for e in found[name]):
            failures.append(f"missed {want} in the {name} probe")
    if any("kept_helper" in e for e in found["leak"]):
        failures.append("flagged kept_helper, which is inside the namespace")
    if any("memcpy" in e or "std::" in e for e in found["call"]):
        failures.append("flagged a C library or standard library reference: " + "; ".join(found["call"]))
    if found["clean"]:
        failures.append("rejected a clean object: " + "; ".join(found["clean"]))
    raised = raised_instructions(RAISED)
    if len(raised) != 3 or not any("vaddps" in e and "helper" in e for e in raised) or \
            not any("vmulss" in e and "Scale" in e for e in raised) or \
            not any("roundps" in e and "N_SSE2" in e for e in raised):
        failures.append("misjudged raised instructions: " + "; ".join(raised))
    if raised_instructions(RAISED.replace("N_SSE2", "N_AVX2").replace("N_SSE4", "N_AVX2")):
        failures.append("flagged AVX in an object whose flags allow it everywhere")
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
