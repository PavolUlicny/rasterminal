"""Check every project #include in src/ against the module table, the per-ISA code and the CPU backend.

The module table is the USES list of each rasterminal_module() call in src/CMakeLists.txt, so linking and
this check cannot disagree. Header-only use links nothing, which is why this check exists.

Per-ISA code (src/simd/begin.h) is compiled once per CPU level, inside the level's namespace: the
*_isa.cpp sources between begin.h and end.h, and region headers, which are *_isa.h and, in the CPU backend,
every header of a region folder. A region header includes nothing but region headers, and names what else
it uses in `// Needs:` lines of its opening comment; the per-ISA source includes those before it opens the
region. Only per-ISA code and src/simd/ name Highway, and nothing uses CPU intrinsics.

The CPU backend has a table of its own, CPU_FOLDERS. Host code is compiled once. It meets region code only
at plain data (data/) and the kernel table (kernels.h), and there only src/render/cpu/simd/ names Highway.

The app modules in TERMINAL_FREE may not reach a terminal header at any depth, so a front end without
a terminal can use them.
Exits 1 and lists each violation.
"""

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Files directly under src/ that every module may include.
SHARED = {"src/version.h"}

# Allowed despite the table: output reads the image type and nothing else from render, and the parts of
# the app that know no terminal write PNG files.
PNG = "src/output/png/png.h"
EXCEPTIONS = {("output", "src/render/image.h"), ("app_common", PNG), ("app_headless", PNG)}

# Modules that must work without a terminal: nothing they include, at any depth, is one of these.
TERMINAL_FREE = ("app_common", "app_headless")
TERMINAL_HEADERS = re.compile(r"src/(?:terminal/|ui/terminal_cells\.h|output/(?!png/))")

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
# Other ways to name a project file, which the checks below would miss.
ODD_INCLUDE = re.compile(r'^\s*#\s*(?:include|import)\s*(?:"\.|<src/)')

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
    "levels.h": ("border", ()),
    "levels.cpp": ("border", ("kernels.h", "levels.h")),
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
# What the shared math headers may include inside the region besides region headers.
CPU_SHARED_MATH = "src/render/shaders/shared/"

# These open and close the region, so only a per-ISA source includes them.
SIMD_DIR = "src/simd/"
SIMD_FRAME = [SIMD_DIR + "begin.h", SIMD_DIR + "end.h"]
# The file of the CPU backend besides simd/ that may name Highway, and the names the frame of a per-ISA
# file has.
CPU_HIGHWAY = "kernels_isa.cpp"
HIGHWAY = re.compile(r"\b(?:hn|hwy)::|\bHWY_(?!(?:NAMESPACE|TARGET_INCLUDE|TARGET_TOGGLE)\b)\w+")
# Vector types and instructions of one CPU or compiler, by header, type, function or builtin.
INTRINSICS = re.compile(r"\b(?:\w*intrin|arm_neon|arm_sve|altivec)\.h\b|\b_mm\d*_\w+|\b__m\d+[a-z]*\b|"
                        r"\b(?:u?int|float|poly)\d+x\d+(?:x\d+)?_t\b|\bv(?:ld|st)\d\w*_[a-z]\d+\b|\bvector_size\b|"
                        r"\b__vector\b|\b__builtin_(?:ia32|neon|aarch64|altivec|vsx|lsx|lasx)_\w+")

ANY_INCLUDE = re.compile(r'^\s*#\s*(?:include|import)\s*[<"]([^>"]+)[>"]')
NEEDS = re.compile(r"^\s*// Needs: (.*)$")

SOURCE_SUFFIXES = (".h", ".cpp", ".c", ".mm", ".slang", ".hlsl")


def module_table():
    # Without comments, whose parentheses would end a call early.
    text = re.sub(r"#.*", "", (ROOT / "src/CMakeLists.txt").read_text())
    table = {}
    for m in re.finditer(r"rasterminal_module\((\w+)(.*?)\)", text, re.S):
        name, body = m.group(1), m.group(2)
        uses = re.search(r"\bUSES\b(.*?)(?:\b(?:SOURCES|LIBS)\b|$)", body, re.S)
        table[name] = set(uses.group(1).split()) if uses else set()
    table["app"] = set(table)  # main.cpp
    return table


def module_of(rel):
    parts = rel.split("/")
    if len(parts) < 3:
        return None
    # Each folder of src/app is a module of its own.
    return "app_" + parts[2] if parts[1] == "app" and len(parts) > 3 else parts[1]


def check_text(rel, text, table):
    """Returns the violations in one file."""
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
        if ODD_INCLUDE.match(line):
            errors.append(f'{rel}:{n}: include project files as "src/..."')
        m = INCLUDE.match(line)
        if not m:
            continue
        target = m.group(1)
        # Vendored libraries have their own src/ trees on the include path.
        if target in SHARED or not (ROOT / target).exists():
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


def check_terminal_free(rel, cache):
    """Returns the terminal headers a file of a TERMINAL_FREE module reaches, with the way there."""
    errors = []
    seen = {rel}
    todo = [(rel,)]
    while todo:
        path = todo.pop()
        if path[-1] not in cache:
            text = (ROOT / path[-1]).read_text(errors="replace")
            found = (INCLUDE.match(line) for line in text.splitlines())
            cache[path[-1]] = [m.group(1) for m in found if m and (ROOT / m.group(1)).exists()]
        for target in cache[path[-1]]:
            if target in seen:
                continue
            seen.add(target)
            if TERMINAL_HEADERS.match(target):
                errors.append(f"{' -> '.join((*path, target))}: {module_of(rel)} may not know the terminal")
            else:
                todo.append((*path, target))
    return errors


def cpu_folder(rel):
    """The key of CPU_FOLDERS for a path under src/render/cpu, or None."""
    sub = rel[len(CPU_DIR):]
    key = sub.split("/")[0] + "/" if "/" in sub else sub
    return key if key in CPU_FOLDERS else None


def is_region_header(rel):
    if rel.startswith(CPU_DIR):
        folder = cpu_folder(rel)
        return folder is not None and CPU_FOLDERS[folder][0] == CPU_REGION and rel.endswith(".h")
    return rel.endswith("_isa.h")


def may_name_highway(rel):
    if rel.startswith(CPU_DIR):
        return cpu_folder(rel) == "simd/" or rel == CPU_DIR + CPU_HIGHWAY
    return rel.startswith(SIMD_DIR) or rel.endswith(("_isa.cpp", "_isa.h"))


def check_per_isa(rel, text):
    """Returns the violations of the rules for per-ISA code in any file."""
    errors = []
    source = rel.endswith("_isa.cpp")
    in_region = is_region_header(rel)
    highway = may_name_highway(rel)
    shared_math = cpu_folder(rel) == "math/" if rel.startswith(CPU_DIR) else False
    frame = []
    for n, line in enumerate(text.splitlines(), 1):
        code = line.split("//")[0]
        if found := INTRINSICS.search(code):
            errors.append(f"{rel}:{n}: {found[0]}: use Highway")
        if not highway and (found := HIGHWAY.search(code)):
            errors.append(f"{rel}:{n}: {found[0]}: only per-ISA code uses Highway, in the CPU backend only simd/")
        m = ANY_INCLUDE.match(line)
        if not m:
            continue
        target = m.group(1)
        if target in SIMD_FRAME:
            frame.append(target)
            in_region = frame == SIMD_FRAME[:1]
            continue
        shared = shared_math and target.startswith(CPU_SHARED_MATH)
        if in_region and not is_region_header(target) and not shared:
            errors.append(f"{rel}:{n}: {target} would land inside the level's namespace; name it in Needs")
        if not in_region and is_region_header(target):
            errors.append(f"{rel}:{n}: {target} belongs inside the level's namespace")
    if frame != (SIMD_FRAME if source else []):
        errors.append(f"{rel}: a per-ISA source, *_isa.cpp, opens its region with {SIMD_FRAME[0]} and ends it with "
                      f"{SIMD_FRAME[1]}, and nothing else includes them")
    return errors


def check_cpu(rel, text):
    """Returns the violations of the CPU backend's folder rules in one of its files."""
    folder = cpu_folder(rel)
    if folder is None:
        return [f"{rel}: not in a folder of CPU_FOLDERS"]
    errors = []
    _, others = CPU_FOLDERS[folder]

    def check_folder(target, n):
        to = cpu_folder(target)
        if to not in others and (to != folder or not to.endswith("/")):
            errors.append(f"{rel}:{n}: {folder} may not use {target[len(CPU_DIR):]}")

    for n, line in enumerate(text.splitlines(), 1):
        if m := NEEDS.match(line):
            for need in filter(None, map(str.strip, m.group(1).split(","))):
                if not need.startswith(("<", "src/")):
                    check_folder(CPU_DIR + need, n)
        m = ANY_INCLUDE.match(line)
        if m and m.group(1).startswith(CPU_DIR):
            check_folder(m.group(1), n)
    return errors


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    table = module_table()
    errors = []
    includes = {}
    for path in sorted((ROOT / "src").rglob("*")):
        if path.suffix in SOURCE_SUFFIXES:
            rel, text = path.relative_to(ROOT).as_posix(), path.read_text(errors="replace")
            errors += check_text(rel, text, table)
            if module_of(rel) in TERMINAL_FREE:
                errors += check_terminal_free(rel, includes)
            errors += check_per_isa(rel, text)
            if rel.startswith(CPU_DIR):
                errors += check_cpu(rel, text)
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
