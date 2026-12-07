#!/usr/bin/env python3
"""Check every project #include in src/ against the module table.

The table is the USES list of each rasterminal_module() call in CMakeLists.txt, so linking and
this check cannot disagree. Header-only use links nothing, which is why this check exists.
Exits 1 and lists each violation.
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

# Only the Vulkan layer may see the Vulkan API, directly or through volk and VMA.
VULKAN_HEADERS = re.compile(r'^\s*#\s*include\s*[<"](vulkan/|volk\.h|vk_mem_alloc\.h)')
VULKAN_DIR = "src/render/gpu/vulkan/"

INCLUDE = re.compile(r'^\s*#\s*include\s*"(src/[^"]+)"')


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


def main():
    table = module_table()
    errors = []
    for path in sorted((ROOT / "src").rglob("*")):
        if path.suffix not in (".h", ".cpp", ".c", ".slang", ".hlsl"):
            continue
        rel = path.relative_to(ROOT).as_posix()
        mod = module_of(rel)
        if mod not in table:
            if rel not in SHARED:
                errors.append(f"{rel}: not in a module directory")
            continue
        for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1):
            if VULKAN_HEADERS.match(line) and not rel.startswith(VULKAN_DIR):
                errors.append(f"{rel}:{n}: Vulkan headers belong to {VULKAN_DIR}")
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
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
