#!/usr/bin/env python3
"""Check every project #include in src/ against the module table.

The table is the USES list of each rasterminal_module() call in CMakeLists.txt, so linking and
this check cannot disagree. Header-only use links nothing, which is why this check exists.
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
    for path in sorted((ROOT / "src").rglob("*")):
        if path.suffix not in SOURCE_SUFFIXES:
            continue
        rel = path.relative_to(ROOT).as_posix()
        errors += check_text(rel, path.read_text(errors="replace"), table, lambda t: (ROOT / t).exists())
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
