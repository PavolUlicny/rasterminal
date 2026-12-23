#!/usr/bin/env python3
"""Check every project #include in src/ against the module table and the CPU backend's folders.

The module table is the USES list of each rasterminal_module() call in CMakeLists.txt, so linking and
this check cannot disagree. Header-only use links nothing, which is why this check exists.

The CPU backend has a table of its own, CPU_FOLDERS. Host code is compiled once; region code is
compiled once per CPU level, inside the level's namespace. They meet only at plain data (data/) and
the kernel table (kernels.h). A region header therefore includes nothing but region headers, and
names what else it uses in `// Needs:` lines of its opening comment, which every per-ISA source that
reaches it must include before the region. Its include guard tests HWY_TARGET_TOGGLE, and a per-ISA
source names itself for hwy/foreach_target.h, which includes it once per level
(src/render/cpu/simd/begin.h). Only src/render/cpu/simd/ and the level choice name Highway, and
nothing uses CPU intrinsics.
Exits 1 and lists each violation.

  check_layers.py              check src/
  check_layers.py --self-test  check the checker on built-in good and bad samples
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Files directly under src/ that every module may include.
SHARED = {"src/version.h"}

# Allowed despite the table: output reads the image type and nothing else from render.
EXCEPTIONS = {("output", "src/render/image.h")}

# Within render, the CPU and GPU backends stay apart.
RENDER_SPLIT = ("src/render/cpu/", "src/render/gpu/")

# Only the Vulkan layer may see the Vulkan API, directly or through volk and VMA, and only the Metal
# layer may see Apple's frameworks. Objective-C++ also reaches them through #import and @import.
DIRECTIVE = r'^\s*(?:#\s*(?:include|import)\s*[<"]|@import\s+)'
VULKAN_HEADERS = re.compile(DIRECTIVE + r'(vulkan/|volk\.h|vk_mem_alloc\.h)')
VULKAN_DIR = "src/render/gpu/vulkan/"
METAL_HEADERS = re.compile(
    DIRECTIVE + r'(Metal\w*/|Foundation/|QuartzCore/|objc/|(Metal\w*|Foundation|QuartzCore|ObjectiveC)\b)')
METAL_DIR = "src/render/gpu/metal/"

INCLUDE = re.compile(r'^\s*#\s*(?:include|import)\s*"(src/[^"]+)"')

CPU_DIR = "src/render/cpu/"
CPU_REGION = "region"
# Per folder: its kind and the folders (with /) and files of src/render/cpu it may include besides
# itself. Files directly in src/render/cpu are listed by name. Passes cannot include each other,
# which is what lets one be replaced alone.
_SAMPLING = ("simd/", "math/", "data/")
_PASS = (*_SAMPLING, "texture/", "geometry/")
CPU_FOLDERS = {
    "data/": ("data", ()),
    "kernels.h": ("border", ("data/",)),
    "levels.h": ("border", ("data/",)),
    "levels.cpp": ("border", ("data/", "kernels.h", "levels.h")),
    "simd/": (CPU_REGION, ()),
    "math/": (CPU_REGION, ("simd/",)),
    "texture/": (CPU_REGION, _SAMPLING),
    "geometry/": (CPU_REGION, (*_SAMPLING, "texture/")),
    "setup/": (CPU_REGION, _PASS),
    "raster/": (CPU_REGION, _PASS),
    "shade/": (CPU_REGION, _PASS),
    "ao/": (CPU_REGION, _PASS),
    "transparency/": (CPU_REGION, _PASS),
    "post/": (CPU_REGION, _PASS),
    "kernels_isa.cpp": (CPU_REGION, (*_PASS, "kernels.h", "setup/", "raster/", "shade/", "ao/",
                                     "transparency/", "post/")),
    "scene/": ("host", ("data/", "kernels.h")),
    "front/": ("host", ("data/", "kernels.h", "scene/")),
    "frame/": ("host", ("data/", "kernels.h", "levels.h", "scene/", "front/")),
}
# (file, what it names) pairs allowed despite the table. One that nothing uses is an error.
CPU_EXCEPTIONS = {
    # shade_isa.cpp still holds the composite and the resolve.
    ("shade/shade_isa.cpp", "post/encode.h"),
    ("shade/shade_isa.cpp", "transparency/backdrop.h"),
    # It evaluates the test probes, whose types are in the kernel table.
    ("shade/shade_isa.cpp", "kernels.h"),
    ("shade/shade_isa.h", "kernels.h"),
}
# Region files that are not included at the scope of the level's namespace, and what they are:
# begin.h and end.h open and close the region, the body is compiled into two namespaces of
# shared_math.h, and layers.h uses names of the anonymous namespace shade_isa.cpp includes it in.
CPU_FRAME = ("simd/begin.h", "simd/end.h")
CPU_NESTED = {"math/shared_math_body.h": "math/shared_math.h", "shade/layers.h": "shade/shade_isa.cpp"}
# Compiled more than once per level, or once per level by a header that has the guard.
CPU_UNGUARDED = ("math/shared_math_body.h", "simd/plain.h", "simd/hwy.h")
# What the shared math headers may include inside the region besides region headers.
CPU_SHARED_MATH = "src/render/shaders/shared/"

# The files besides simd/ that may name Highway, and the names the frame of a per-ISA file has.
CPU_HIGHWAY = ("kernels_isa.cpp", "levels.cpp")
HIGHWAY = re.compile(r"\b(?:hn|hwy)::|\bHWY_(?!(?:NAMESPACE|TARGET_INCLUDE|TARGET_TOGGLE)\b)\w+")
# Vector types and instructions of one CPU or compiler, by header, type, function or builtin.
INTRINSICS = re.compile(r"\b(?:\w*intrin|arm_neon|arm_sve|altivec)\.h\b|\b_mm\d*_\w+|\b__m\d+[a-z]*\b|"
                        r"\b(?:u?int|float|poly)\d+x\d+(?:x\d+)?_t\b|\bv(?:ld|st)\d\w*_[a-z]\d+\b|\bvector_size\b|"
                        r"\b__vector\b|\b__builtin_(?:ia32|neon|aarch64|altivec|vsx|lsx|lasx)_\w+")

FOREACH_TARGET = "hwy/foreach_target.h"

ANY_INCLUDE = re.compile(r'^\s*#\s*(?:include|import)\s*([<"])([^>"]+)[>"]')
NEEDS = re.compile(r"^\s*// Needs: (.*)$")

SOURCE_SUFFIXES = (".h", ".cpp", ".c", ".mm", ".slang", ".hlsl")


def module_table():
    text = (ROOT / "CMakeLists.txt").read_text()
    table = {}
    for m in re.finditer(r"rasterminal_module\((\w+)(.*?)\)", text, re.S):
        name, body = m.group(1), m.group(2)
        uses = re.search(r"\bUSES\b(.*?)(?:\b(?:SOURCES|LIBS)\b|$)", body, re.S)
        table[name] = set(uses.group(1).split()) if uses else set()
    table["app"] = set(table)
    return table


def module_of(rel):
    parts = rel.split("/")
    if len(parts) < 3:
        return None
    return parts[1]


def check_text(rel, text, table, exists):
    """Returns the violations in one file; exists(target) says whether a src/ path is a project file."""
    errors = []
    mod = module_of(rel)
    if mod not in table:
        if rel not in SHARED:
            errors.append(f"{rel}: not in a module directory")
        return errors
    for n, line in enumerate(text.splitlines(), 1):
        if VULKAN_HEADERS.match(line) and not rel.startswith(VULKAN_DIR):
            errors.append(f"{rel}:{n}: Vulkan headers belong to {VULKAN_DIR}")
        if METAL_HEADERS.match(line) and not rel.startswith(METAL_DIR):
            errors.append(f"{rel}:{n}: Apple framework headers belong to {METAL_DIR}")
        m = INCLUDE.match(line)
        if not m:
            continue
        target = m.group(1)
        # Vendored libraries have their own src/ trees on the include path.
        if target in SHARED or not exists(target):
            continue
        dep = module_of(target)
        if dep is None:
            errors.append(f"{rel}:{n}: includes {target}, which is in no module")
            continue
        if dep != mod and dep not in table[mod] and (mod, target) not in EXCEPTIONS:
            errors.append(f"{rel}:{n}: {mod} may not use {dep} ({target})")
        for a, b in (RENDER_SPLIT, RENDER_SPLIT[::-1]):
            if rel.startswith(a) and target.startswith(b):
                errors.append(f"{rel}:{n}: {a} may not include {b}")
    return errors


def cpu_folder(rel):
    """The key of CPU_FOLDERS for a path under src/render/cpu, or None."""
    sub = rel[len(CPU_DIR):]
    key = sub.split("/")[0] + "/" if "/" in sub else sub
    return key if key in CPU_FOLDERS else None


def cpu_needs(text):
    """The names in a header's Needs lines."""
    lines = (NEEDS.match(l) for l in text.splitlines())
    return [n.strip() for m in lines if m for n in m.group(1).split(",") if n.strip()]


def level_guard(rel, text):
    """What is wrong with a region header's include guard, or None. `#pragma once` and a plain guard would
    leave every level but the first without the header."""
    name = "RT_" + re.sub(r"\W", "_", rel[len(CPU_DIR):]).upper()
    guard = (f"#if defined({name}) == defined(HWY_TARGET_TOGGLE)\n#ifdef {name}\n#undef {name}\n#else\n"
             f"#define {name}\n#endif\n")
    if not text.startswith(guard) or not text.endswith("\n#endif\n"):
        return f"has no per-level include guard, which starts with {guard.splitlines()[0]}"
    return None


def source_frame(rel, text):
    """What is wrong with the lines that have foreach_target.h compile a per-ISA source once per level."""
    lines = ["#undef HWY_TARGET_INCLUDE", f'#define HWY_TARGET_INCLUDE "{rel}"', f'#include "{FOREACH_TARGET}"',
             f'#include "{CPU_DIR}simd/begin.h"']
    if "\n".join(lines) + "\n" not in text:
        return "does not open its region with these lines: " + "; ".join(lines)
    return None


def check_cpu(files, exists):
    """Returns the violations of the CPU backend's folder rules; files maps paths to their text."""
    errors = []
    used = set()
    cpu = {rel: text for rel, text in files.items() if rel.startswith(CPU_DIR)}

    def allowed(rel, target):
        """Whether the file may name the src/render/cpu path `target`, both without CPU_DIR."""
        own, to = cpu_folder(CPU_DIR + rel), cpu_folder(CPU_DIR + target)
        if to is not None and (own == to and to.endswith("/") or to in CPU_FOLDERS[own][1]):
            return True
        if (rel, target) in CPU_EXCEPTIONS:
            used.add((rel, target))
            return True
        return False

    def includes(text):
        found = ((n, ANY_INCLUDE.match(l)) for n, l in enumerate(text.splitlines(), 1))
        return [(n, m.group(1), m.group(2)) for n, m in found if m]

    def region_headers(rel, seen):
        """Adds the region headers `rel` includes, directly or not, to `seen`."""
        for _, _, target in includes(cpu.get(rel, "")):
            folder = cpu_folder(target) if target.startswith(CPU_DIR) else None
            if folder and CPU_FOLDERS[folder][0] == CPU_REGION and target not in seen:
                seen.add(target)
                region_headers(target, seen)
        return seen

    begin = cpu.get(CPU_DIR + "simd/begin.h", "")
    provided = {f"<{target}>" for _, quote, target in includes(begin) if quote == "<"}
    for rel, text in sorted(cpu.items()):
        sub = rel[len(CPU_DIR):]
        folder = cpu_folder(rel)
        if folder is None:
            errors.append(f"{rel}: not in a folder of CPU_FOLDERS")
            continue
        region = CPU_FOLDERS[folder][0] == CPU_REGION
        source = region and sub.endswith("_isa.cpp")
        header = region and not source and sub not in CPU_FRAME
        if region and sub.endswith(".cpp") and not source:
            errors.append(f"{rel}: a source in a region folder ends in _isa.cpp")
        if not region and sub.endswith("_isa.cpp"):
            errors.append(f"{rel}: a per-ISA source belongs in a region folder")
        if header and sub not in CPU_UNGUARDED and (wrong := level_guard(rel, text)):
            errors.append(f"{rel}: {wrong}")
        if source and (wrong := source_frame(rel, text)):
            errors.append(f"{rel}: {wrong}")
        for n, line in enumerate(text.splitlines(), 1):
            code = line.split("//")[0]
            if found := INTRINSICS.search(code):
                errors.append(f"{rel}:{n}: {found[0]}: use an operation of simd/")
            if folder != "simd/" and sub not in CPU_HIGHWAY and (found := HIGHWAY.search(code)):
                errors.append(f"{rel}:{n}: {found[0]}: only simd/ uses Highway")
        above, opened, closed = set(), False, False
        for n, quote, target in includes(text):
            if target == FOREACH_TARGET:
                if not source:
                    errors.append(f"{rel}:{n}: only a per-ISA source includes {FOREACH_TARGET}")
                continue
            name = target[len(CPU_DIR):] if target.startswith(CPU_DIR) else None
            to = cpu_folder(target) if name else None
            to_region = to is not None and CPU_FOLDERS[to][0] == CPU_REGION
            if name in CPU_FRAME:
                if not source:
                    errors.append(f"{rel}:{n}: only a per-ISA source opens a region")
                opened, closed = opened or name == CPU_FRAME[0], name == CPU_FRAME[1]
                continue
            if name and not allowed(sub, name):
                errors.append(f"{rel}:{n}: {folder} may not include {name}")
            if name in CPU_NESTED and CPU_NESTED[name] != sub:
                errors.append(f"{rel}:{n}: only {CPU_NESTED[name]} includes {name}")
            if to_region and not region:
                errors.append(f"{rel}:{n}: {name} compiles only inside a per-ISA region")
            inside = header or (source and opened)
            shared = folder == "math/" and target.startswith(CPU_SHARED_MATH)
            if inside and not to_region and not shared:
                errors.append(f"{rel}:{n}: {target} would land inside the level's namespace; name it in Needs")
            if source and not opened:
                if to_region:
                    errors.append(f"{rel}:{n}: {name} compiles only inside a per-ISA region")
                above.add(f"<{target}>" if quote == "<" else name or target)
                if name == "kernels.h":  # its users get the types its kernels take
                    above.update(d[len(CPU_DIR):] for _, _, d in includes(cpu.get(target, ""))
                                 if d.startswith(CPU_DIR + "data/"))
        if source and not (opened and closed):
            errors.append(f"{rel}: a per-ISA source opens its region with simd/begin.h and ends with simd/end.h")
        needs = cpu_needs(text)
        if needs and not header:
            errors.append(f"{rel}: only region headers have Needs lines")
        for need in needs:
            if need.startswith("<") or need.startswith("src/"):
                if need.startswith("src/") and not exists(need):
                    errors.append(f"{rel}: needs {need}, which does not exist")
                continue
            if CPU_DIR + need not in cpu:
                errors.append(f"{rel}: needs {need}, which does not exist")
            elif not allowed(sub, need):
                errors.append(f"{rel}: {folder} may not need {need}")
        if source:
            for used_header in sorted(region_headers(rel, set())):
                for need in cpu_needs(cpu.get(used_header, "")):
                    if need not in above | provided:
                        errors.append(f"{rel}: {used_header[len(CPU_DIR):]} needs {need} included before the region")
    for file, target in sorted(CPU_EXCEPTIONS - used):
        errors.append(f"{CPU_DIR}{file}: the exception for {target} is unused; remove it")
    return errors


# (path, text, whether the checker must accept it). The table and the file set are fixed below.
SAMPLES = [
    ("src/render/gpu/metal/device.mm", '#import <Metal/Metal.h>\n#import "src/render/gpu/layer.h"\n', True),
    ("src/render/gpu/metal/passes.mm", "@import Metal;\n#include <Foundation/Foundation.h>\n", True),
    ("src/render/gpu/vulkan/device.cpp", "#include <volk.h>\n#include <vulkan/vulkan_core.h>\n", True),
    ("src/render/gpu/gpu_backend.cpp", '#include "src/render/gpu/layer.h"\n', True),
    ("src/render/gpu/gpu_backend.cpp", "#import <Metal/Metal.h>\n", False),
    ("src/render/gpu/gpu_backend.cpp", "@import Foundation;\n", False),
    ("src/render/gpu/gpu_backend.cpp", "  #  include <objc/runtime.h>\n", False),
    ("src/render/gpu/vulkan/device.cpp", "#include <QuartzCore/CAMetalLayer.h>\n", False),
    ("src/render/gpu/metal/device.mm", "#include <vulkan/vulkan_core.h>\n", False),
    ("src/render/gpu/metal/device.mm", '#import "src/render/cpu/shade.h"\n', False),
    ("src/render/gpu/metal/device.mm", '#import "src/viewer/actions.h"\n', False),
    ("src/render/gpu/metal/device.mm", '#import "src/import/scene.h"\n', True),
    ("src/platform/files.mm", "#import <Foundation/Foundation.h>\n", False),
    ("src/render/cpu/shade.cpp", "#include <MetalKit/MetalKit.h>\n", False),
    ("src/render/cpu/shade.cpp", "#include <MetalFX/MetalFX.h>\n", False),
    ("src/render/cpu/shade.cpp", '#include "src/render/cpu/shade.h"\n#include <metal_stdlib.h>\n', True),
]


# A CPU backend that passes check_cpu, and changes to it that each must fail: a path, its text and part of
# the message. Region files are written without what _framed adds.
def _framed(path, text):
    """A region header's text inside its include guard, a per-ISA source's inside its region."""
    if path.endswith("_isa.cpp"):
        return (f'#include "src/render/cpu/data/frame.h"\n#include <algorithm>\n#undef HWY_TARGET_INCLUDE\n'
                f'#define HWY_TARGET_INCLUDE "{CPU_DIR}{path}"\n#include "hwy/foreach_target.h"\n'
                f'#include "src/render/cpu/simd/begin.h"\nnamespace render::cpu::HWY_NAMESPACE\n{{\n{text}}}\n'
                '#include "src/render/cpu/simd/end.h"\n')
    folder = CPU_FOLDERS.get(path.split("/")[0] + "/")
    if not folder or folder[0] != CPU_REGION or not path.endswith(".h") or path in (*CPU_FRAME, *CPU_UNGUARDED):
        return text
    name = "RT_" + re.sub(r"\W", "_", path).upper()
    return (f"#if defined({name}) == defined(HWY_TARGET_TOGGLE)\n#ifdef {name}\n#undef {name}\n#else\n"
            f"#define {name}\n#endif\n\n{text}\n#endif\n")


_SHADE = "".join(f'#include "src/render/cpu/{h}"\n' for h in
                 ("shade/shade_isa.h", "post/encode.h", "transparency/backdrop.h", "shade/layers.h"))
CPU_GOOD = {path: _framed(path, text) for path, text in {
    "data/frame.h": "#include <cstdint>\n#include \"src/scene/types.h\"\n",
    "kernels.h": '#include "src/render/cpu/data/frame.h"\n',
    "simd/begin.h": "#include <bit>\n",
    "simd/end.h": "",
    "simd/simd.h": "// _mm_add_ps\nauto x = hn::Add(a, b);\n",
    "math/shared_math.h": '#include "src/render/cpu/simd/simd.h"\n#include "src/render/cpu/math/shared_math_body.h"\n'
                          '#include "src/render/shaders/shared/srgb.slang"\n',
    "math/shared_math_body.h": "",
    "geometry/reconstruct.h": '// Needs: data/frame.h, <algorithm>, <bit>\n#include "src/render/cpu/simd/simd.h"\n',
    "raster/raster_isa.h": "// Needs: data/frame.h\n",
    "raster/raster_isa.cpp": '#include "src/render/cpu/geometry/reconstruct.h"\n'
                             '#include "src/render/cpu/raster/raster_isa.h"\n',
    "post/encode.h": "",
    "transparency/backdrop.h": "",
    "shade/layers.h": "",
    "shade/shade_isa.h": "// Needs: kernels.h\n",
    "shade/shade_isa.cpp": _SHADE,
    "scene/inputs.cpp": '#include "src/render/cpu/data/frame.h"\n#include "src/render/background.h"\n',
    "front/front_end.cpp": '#include "src/render/cpu/kernels.h"\n#include "src/render/cpu/scene/inputs.h"\n',
}.items()}
CPU_GOOD["shade/shade_isa.cpp"] = '#include "src/render/cpu/kernels.h"\n' + CPU_GOOD["shade/shade_isa.cpp"]
CPU_BAD = [(path, _framed(path, text), message) for path, text, message in (
    ("misc/x.h", "", "not in a folder"),
    ("data/frame.h", '#include "src/render/cpu/kernels.h"\n', "data/ may not include kernels.h"),
    ("scene/inputs.cpp", '#include "src/render/cpu/front/front_end.h"\n', "scene/ may not include front/front_end.h"),
    ("scene/inputs.cpp", '#include "src/render/cpu/geometry/reconstruct.h"\n', "only inside a per-ISA region"),
    ("scene/x_isa.cpp", "", "belongs in a region folder"),
    ("raster/x.cpp", "", "ends in _isa.cpp"),
    ("raster/x_isa.cpp", '#include "src/render/cpu/post/encode.h"\n', "raster/ may not include post/encode.h"),
    ("raster/x_isa.cpp", "#include <vector>\n", "would land inside"),
    ("geometry/reconstruct.h", "#include <algorithm>\n", "would land inside"),
    ("geometry/reconstruct.h", '#include "src/math/linalg.h"\n', "would land inside"),
    ("geometry/reconstruct.h", '#include "src/render/cpu/data/frame.h"\n', "would land inside"),
    ("geometry/reconstruct.h", '#include "src/render/shaders/shared/srgb.slang"\n', "would land inside"),
    ("geometry/reconstruct.h", '#include "src/render/cpu/math/shared_math_body.h"\n', "only math/shared_math.h includes"),
    ("geometry/reconstruct.h", '#include "src/render/cpu/simd/begin.h"\n', "only a per-ISA source opens"),
    ("geometry/reconstruct.h", "// Needs: kernels.h\n", "geometry/ may not need kernels.h"),
    ("geometry/reconstruct.h", "// Needs: data/none.h\n", "does not exist"),
    ("geometry/reconstruct.h", "// Needs: src/none.h\n", "does not exist"),
    ("simd/simd.h", "// Needs: data/frame.h\n", "simd/ may not need data/frame.h"),
    ("data/frame.h", "// Needs: <bit>\n", "only region headers have Needs lines"),
    ("data/frame.h", '#include "hwy/foreach_target.h"\n', "only a per-ISA source includes"),
    ("shade/shade_isa.cpp", "", "is unused; remove it"),
    ("simd/simd.h", "__m256 x;\n", "use an operation of simd/"),
    ("simd/simd.h", "auto x = _mm_add_ps(a, b);\n", "use an operation of simd/"),
    ("simd/begin.h", "#include <immintrin.h>\n", "use an operation of simd/"),
    ("raster/x_isa.cpp", "auto x = vld1q_f32(p);\n", "use an operation of simd/"),
    ("raster/x_isa.cpp", "float32x4_t x;\n", "use an operation of simd/"),
    ("raster/x_isa.cpp", "using V = float __attribute__((vector_size(32)));\n", "use an operation of simd/"),
    ("raster/x_isa.cpp", "auto x = hn::Add(a, b);\n", "only simd/ uses Highway"),
    ("raster/x_isa.cpp", "#if HWY_MAX_BYTES >= 32\n#endif\n", "only simd/ uses Highway"),
)]
_SOURCE = _framed("raster/x_isa.cpp", "")
CPU_BAD += [
    ("raster/x_isa.cpp", _SOURCE.replace("end.h", "begin.h"), "ends with simd/end.h"),
    ("raster/x_isa.cpp", _framed("raster/x_isa.cpp", '#include "src/render/cpu/geometry/reconstruct.h"\n').replace(
        "#include <algorithm>\n", ""), "geometry/reconstruct.h needs <algorithm>"),
    ("raster/x_isa.cpp", _SOURCE.replace("data/frame.h", "simd/simd.h"), "only inside a per-ISA region"),
    ("raster/x_isa.cpp", _SOURCE.replace("x_isa.cpp", "raster_isa.cpp"), "does not open its region"),
    ("raster/x_isa.cpp", _SOURCE.replace("#undef HWY_TARGET_INCLUDE\n", ""), "does not open its region"),
    ("geometry/reconstruct.h", "#pragma once\n", "per-level include guard"),
    ("geometry/reconstruct.h", CPU_GOOD["simd/simd.h"], "per-level include guard"),
]


def cpu_self_test():
    def errors(change=None):
        files = dict(CPU_GOOD)
        if change:
            files[change[0]] = change[1]
        return check_cpu({CPU_DIR + p: t for p, t in files.items()}, lambda target: "none" not in target)

    failures = [f"good CPU files rejected: {e}" for e in errors()]
    for path, text, message in CPU_BAD:
        found = errors((path, text))
        if not any(message in e for e in found):
            failures.append(f"bad CPU file accepted: {path}: wanted '{message}', got {found}")
    return failures


def self_test():
    table = {"render": {"import"}, "import": set(), "viewer": {"render"}, "platform": set(),
             "app": {"render", "import", "viewer", "platform"}}
    files = {"src/render/gpu/layer.h", "src/render/cpu/shade.h", "src/viewer/actions.h",
             "src/import/scene.h"}
    failures = []
    for rel, text, ok in SAMPLES:
        errors = check_text(rel, text, table, files.__contains__)
        if ok and errors:
            failures.append(f"accepted sample rejected: {'; '.join(errors)}")
        if not ok and not errors:
            failures.append(f"bad sample accepted: {rel}: {text.strip()}")
    failures += cpu_self_test()
    for f in failures:
        print(f)
    print("self-test " + ("failed" if failures else "passed"))
    return 1 if failures else 0


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    if argv[1:]:
        print("usage: check_layers.py [--self-test]")
        return 2
    table = module_table()
    errors = []
    files = {path.relative_to(ROOT).as_posix(): path.read_text(errors="replace")
             for path in sorted((ROOT / "src").rglob("*")) if path.suffix in SOURCE_SUFFIXES}
    for rel, text in files.items():
        errors += check_text(rel, text, table, lambda t: (ROOT / t).exists())
    errors += check_cpu(files, lambda t: (ROOT / t).exists())
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
