#!/usr/bin/env python3
"""Require vector code for the SIMD layer's operations at the x86-64 baseline level (SSE2).

  check_simd_codegen.py [--objdump OBJDUMP] MANIFEST
  check_simd_codegen.py --self-test

MANIFEST is the cpu_isa_objects_<config>.txt that CMake writes (tools/check_isa_objects.py). The
check disassembles its baseline objects and reads the probe functions in namespace codegen of
tests/render/cpu/simd_checks_isa.cpp, which apply the 8-wide operations of src/render/cpu/simd/
to memory. SSE2 holds a vector in two registers, and a compiler that finds no 256-bit operation
may expand it lane by lane instead of in halves. The check fails when a probe holds
- a scalar float compare, arithmetic or conversion (ucomiss, cmpltss, addss, cvttss2si),
- a scalar integer select or multiply (cmov, setcc outside the mask reductions, imul),
- a lane moved between vector and general registers (pextrw, pinsrw, movd from xmm),
- an 8-lane mask held in 16-bit lanes, as Clang makes when it merges two 4-lane compares
  (packssdw or packsswb, or pslld by 31 and then psrad by 31 on one register),
- a call, which could hide any of these in another function.
It also fails when a probe is missing, so a renamed probe cannot pass silently. The objects are
compiled without LTO, so they hold machine code, and the output of GNU or LLVM objdump parses.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

PROBES = ("compares_f32", "compares_i32", "compares_u32", "arithmetic", "masks", "reductions")
# any() and all() return a bool, which takes a setcc in the probe that stores it.
SETCC_ALLOWED = ("reductions",)

FUNC = re.compile(r"^[0-9a-f]+ <(.+)>:$")
INSN = re.compile(r"^\s*[0-9a-f]+:\s+(\S+)\s*(.*)$")
PROBE = re.compile(r"^render::cpu::baseline::.*\bcodegen::(\w+)\(")

FORBIDDEN = [
    (re.compile(r"^u?comiss$|^cmp\w*ss$"), "scalar float compare"),
    (re.compile(r"^(add|sub|mul|div|min|max|sqrt|rcp|rsqrt|round)ss$|^cvt\w*ss"),
     "scalar float arithmetic or conversion"),
    (re.compile(r"^cmov\w+$"), "scalar select"),
    (re.compile(r"^imul[wlq]?$"), "scalar multiply"),
    (re.compile(r"^p(extr|insr)w$"), "lane moved through a general register"),
    (re.compile(r"^packss(dw|wb)$"), "mask narrowed to 16-bit lanes"),
    (re.compile(r"^callq?$"), "call"),
]
SETCC = re.compile(r"^set\w+$")
VECTOR_TO_GPR = re.compile(r"^mov[dq]$")
SHIFT_31 = re.compile(r"^\$0x1f,(%xmm\d+)$")
# AT&T syntax writes the last operand.
DESTINATION = re.compile(r"(%xmm\d+)$")


def parse(text):
    """{demangled function name: [(mnemonic, operands without spaces)]} from objdump -d output."""
    functions = {}
    body = None
    for line in text.splitlines():
        m = FUNC.match(line)
        if m:
            body = functions.setdefault(m.group(1), [])
            continue
        m = INSN.match(line)
        if m and body is not None:
            operands = m.group(2).split("#", 1)[0]
            body.append((m.group(1), re.sub(r"\s+", "", operands)))
        elif not line.strip():
            body = None
    return functions


def check_body(name, body):
    errors = []

    def fail(mnemonic, operands, why):
        errors.append(f"{name}: {why}: {mnemonic} {operands}")

    # Registers whose last write was pslld by 31.
    widened = set()
    for mnemonic, operands in body:
        for pattern, why in FORBIDDEN:
            if pattern.search(mnemonic):
                fail(mnemonic, operands, why)
        if SETCC.match(mnemonic) and name not in SETCC_ALLOWED:
            fail(mnemonic, operands, "scalar select")
        if VECTOR_TO_GPR.match(mnemonic) and re.match(r"^%xmm\d+,%[re]", operands):
            fail(mnemonic, operands, "lane moved through a general register")
        shift = SHIFT_31.match(operands)
        if mnemonic == "psrad" and shift and shift.group(1) in widened:
            fail("pslld/psrad", operands, "mask narrowed to 16-bit lanes")
        written = DESTINATION.search(operands)
        if written:
            widened.discard(written.group(1))
        if mnemonic == "pslld" and shift:
            widened.add(shift.group(1))
    return errors


def check_functions(functions):
    errors = []
    found = set()
    for name, body in functions.items():
        m = PROBE.match(name)
        if not m:
            continue
        found.add(m.group(1))
        errors += check_body(m.group(1), body)
    for probe in PROBES:
        if probe not in found:
            errors.append(f"probe codegen::{probe} not found")
    return errors


def check_manifest(objdump, manifest):
    functions = {}
    for line in Path(manifest).read_text().splitlines():
        if not line.strip():
            continue
        level, _, obj = line.split(None, 2)
        if level != "baseline":
            continue
        out = subprocess.run([objdump, "-d", "-C", "--no-show-raw-insn", obj],
                             capture_output=True, text=True, check=True).stdout
        functions.update(parse(out))
    return check_functions(functions)


# Excerpts of real probe disassembly, cut to the lines that decide the verdict.
GNU_VECTOR = """
0000000000000000 <render::cpu::baseline::(anonymous namespace)::codegen::compares_f32(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	endbr64
   4:	movups (%rsi),%xmm0
   7:	cmpeqps (%rdi),%xmm0
   b:	movmskps %xmm0,%eax
   e:	movss  0x0(%rip),%xmm6        # 16 <render::cpu::baseline::(anonymous namespace)::codegen::compares_f32(unsigned int const*, unsigned int const*, unsigned int*)+0x16>
  16:	pslld  $0x1f,%xmm1
  1b:	psrad  $0x1f,%xmm2
  20:	pslld  $0x1f,%xmm4
  24:	pand   %xmm5,%xmm4
  28:	psrad  $0x1f,%xmm4
  20:	movd   %eax,%xmm3
  24:	ret

0000000000000000 <render::cpu::baseline::(anonymous namespace)::codegen::reductions(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	movmskps %xmm0,%eax
   3:	setne  %r9b
   7:	ret
"""
GNU_LANES = """
0000000000000000 <render::cpu::baseline::(anonymous namespace)::codegen::compares_f32(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	ucomiss %xmm1,%xmm0
   3:	setnp  %al
   6:	cmovne %edx,%eax
   9:	movd   %xmm0,%eax
   d:	imul   %ecx,%eax
  10:	cvttss2si %xmm0,%eax
  14:	ret
"""
LLVM_NARROWED = """
0000000000000000 <render::cpu::baseline::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)>:
       0:      	packssdw	%xmm1, %xmm0
       4:      	punpcklwd	%xmm0, %xmm2
       8:      	pslld	$0x1f, %xmm2
       c:      	movmskps	%xmm1, %eax
       d:      	psrad	$0x1f, %xmm2
      12:      	pinsrw	$0x1, %eax, %xmm3
      17:      	callq	0x1c <foo>
      1c:      	retq
"""
LLVM_VECTOR = """
0000000000000000 <render::cpu::baseline::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)>:
       0:      	movups	(%rdi), %xmm0
       3:      	cmpltps	%xmm4, %xmm2
       7:      	pcmpgtd	%xmm1, %xmm0
       b:      	shll	$0x4, %ecx
       e:      	movaps	(%rip), %xmm4           # 0x15 <render::cpu::baseline::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)+0x15>
      15:      	retq
"""


def self_test():
    failures = []

    def verdicts(text):
        out = []
        for name, body in parse(text).items():
            out += check_body(PROBE.match(name).group(1), body)
        return out

    if verdicts(GNU_VECTOR):
        failures.append("rejected vector code: " + "; ".join(verdicts(GNU_VECTOR)))
    lanes = verdicts(GNU_LANES)
    for mnemonic in ("ucomiss", "setnp", "cmovne", "movd", "imul", "cvttss2si"):
        if not any(f": {mnemonic} " in e for e in lanes):
            failures.append(f"missed {mnemonic} in lane-by-lane code")
    narrowed = verdicts(LLVM_NARROWED)
    for mnemonic in ("packssdw", "pslld/psrad", "pinsrw", "callq"):
        if not any(f": {mnemonic} " in e for e in narrowed):
            failures.append(f"missed {mnemonic} in narrowed mask code")
    if verdicts(LLVM_VECTOR):
        failures.append("rejected LLVM vector code: " + "; ".join(verdicts(LLVM_VECTOR)))
    missing = check_functions(parse(LLVM_VECTOR))
    if len(missing) != len(PROBES) - 1 or not all("not found" in e for e in missing):
        failures.append("miscounted the missing probes: " + "; ".join(missing))
    for f in failures:
        print(f)
    print("self-test " + ("failed" if failures else "passed"))
    return 1 if failures else 0


def main(argv):
    p = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    p.add_argument("--objdump", default="objdump")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("manifest", nargs="?")
    args = p.parse_args(argv[1:])
    if args.self_test:
        return self_test()
    if not args.manifest:
        p.error("a manifest is required")
    errors = check_manifest(args.objdump, args.manifest)
    for e in errors:
        print(e)
    print(f"checked {len(PROBES)} probes")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
