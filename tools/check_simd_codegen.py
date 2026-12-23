#!/usr/bin/env python3
"""Require vector code for the SIMD layer's operations at the x86-64 baseline (SSE2) and the arm64
NEON levels.

  check_simd_codegen.py [--objdump OBJDUMP] MANIFEST
  check_simd_codegen.py --self-test

MANIFEST is the cpu_isa_objects_<config>.txt that CMake writes (tools/check_isa_objects.py). The
check disassembles the object of tests/render/cpu/simd_checks_isa.cpp, which holds every level, and
reads the probe functions in namespace codegen of these two: they apply the operations of
src/render/cpu/simd/ to memory. Both levels hold a vector in two 128-bit registers, and a compiler
that finds no 256-bit operation may expand it lane by lane instead of in halves. The check fails
when a probe holds
- a scalar float compare, arithmetic or conversion (ucomiss, cmpltss, addss, cvttss2si; fcmp,
  fadd, fcvtzs on s registers),
- a scalar integer select or multiply (cmov, setcc outside the mask reductions, imul; csel, cset
  outside the mask reductions, mul on w or x registers),
- a lane moved between vector and general registers (pextrw, pinsrw, movd from xmm; umov, ins,
  fmov between s and w registers, a single-lane ld1 or st1), except the result of an across-lanes
  reduction,
- an 8-lane mask held in 16-bit lanes, as Clang makes when it merges two 4-lane compares
  (packssdw or packsswb, or pslld by 31 and then psrad by 31 on one register; xtn or any 4h, 8h
  or 8b arrangement), except in the mask reductions, which move the packed mask to one general
  register,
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
# bitmask(), any() and all() may pack the two halves into one register for a single pmovmskb, as
# AppleClang 21 does; the narrowed mask ends there instead of driving a select. arm64 has no
# pmovmskb, so Highway narrows the mask to 64 bits and moves those to one general register.
PACK_ALLOWED = ("reductions",)
PACK = re.compile(r"^packss(dw|wb)$")

# The object with the probes, and the levels to read with the instruction set of each.
PROBE_OBJECT = "simd_checks_isa"
LEVELS = {"N_SSE2": "x86", "N_NEON_WITHOUT_AES": "arm64"}

FUNC = re.compile(r"^([0-9a-f]+) <(.+)>:$")
SECTION = re.compile(r"^Disassembly of section (\S+):$")
# Mach-O labels the start of a section with a temporary symbol, which hides the function there.
TEMPORARY = re.compile(r"^ltmp\d+$")
SYMBOL = re.compile(r"^([0-9a-f]+)\s.*?\s(\S+)\s+(?:[0-9a-f]+\s+)?(render::cpu::.*)$")
INSN = re.compile(r"^\s*[0-9a-f]+:\s+(\S+)\s*(.*)$")
PROBE = re.compile(r"^render::cpu::(?:N_SSE2|N_NEON_WITHOUT_AES)::.*\bcodegen::(\w+)\(")

X86_FORBIDDEN = [
    (re.compile(r"^u?comiss$|^cmp\w*ss$"), "scalar float compare"),
    (re.compile(r"^(add|sub|mul|div|min|max|sqrt|rcp|rsqrt|round)ss$|^cvt\w*ss"),
     "scalar float arithmetic or conversion"),
    (re.compile(r"^cmov\w+$"), "scalar select"),
    (re.compile(r"^imul[wlq]?$"), "scalar multiply"),
    (re.compile(r"^p(extr|insr)w$"), "lane moved through a general register"),
    (re.compile(r"^callq?$"), "call"),
]
SETCC = re.compile(r"^set\w+$")
VECTOR_TO_GPR = re.compile(r"^mov[dq]$")
SHIFT_31 = re.compile(r"^\$0x1f,(%xmm\d+)$")
# AT&T syntax writes the last operand.
DESTINATION = re.compile(r"(%xmm\d+)$")

ARM64_FORBIDDEN = [
    (re.compile(r"^(csel|csinc|csinv|csneg|cinc|cinv|cneg|fcsel)$"), "scalar select"),
    (re.compile(r"^(umov|smov|ins)$"), "lane moved through a general register"),
    (re.compile(r"^((sq|uq)?xtn|sqxtun)2?$"), "mask narrowed to 16-bit lanes"),
    (re.compile(r"^(bl|blr|br)$"), "call"),
]
ARM64_CSET = re.compile(r"^cset(m)?$")
# Scalar float work names an s, d or h register or a general register first; vector work names
# a v register. fmov is a move and is judged as one.
ARM64_FLOAT = re.compile(r"^(f(?!mov)\w+|[su]cvtf)$")
ARM64_SCALAR_FIRST = re.compile(r"^[sdhwx]\d+")
ARM64_MULTIPLY = re.compile(r"^(mul|madd|msub|mneg|[su]mull|[su]maddl|[su]msubl)$")
ARM64_GPR_FIRST = re.compile(r"^[wx]\d+,")
ARM64_NARROW_LANES = re.compile(r"\.(4h|8h|8b)\b")
ARM64_LANE_ACCESS = re.compile(r"^(ld|st)[1-4]$")
ARM64_REDUCTION = re.compile(r"^([su]?(add|min|max)v|[su]addlv)$")
ARM64_MASK_MOVE = re.compile(r"^x\d+,d\d+$")
ARM64_GPR = re.compile(r"\b[wx]\d+\b")
ARM64_FP_REG = re.compile(r"\b[sdvq](\d+)\b")
ARM64_FIRST_REG = re.compile(r"^[sdvqbh](\d+)\b")
ARM64_PAIR_LOAD = re.compile(r"^(ldp|ld[1-4]r?)$")


def symbols(text):
    """{(section, address): demangled name} of the project's functions in objdump -t output."""
    found = {}
    for line in text.splitlines():
        m = SYMBOL.match(line)
        if m:
            found[(m.group(2), int(m.group(1), 16))] = m.group(3)
    return found


def parse(text, isa, names=None):
    """{demangled function name: [(mnemonic, operands without spaces)]} from objdump -d output.

    names maps (section, address) to the function a temporary label stands for."""
    # AT&T x86 comments start with #, which arm64 uses for immediates; both objdumps write arm64
    # comments after //.
    comment = "#" if isa == "x86" else "//"
    functions = {}
    body = None
    section = None
    for line in text.splitlines():
        m = SECTION.match(line)
        if m:
            section = m.group(1)
            continue
        m = FUNC.match(line)
        if m:
            name = m.group(2)
            if TEMPORARY.match(name) and names:
                name = names.get((section, int(m.group(1), 16)), name)
            body = functions.setdefault(name, [])
            continue
        m = INSN.match(line)
        if m and body is not None:
            operands = m.group(2).split(comment, 1)[0]
            body.append((m.group(1), re.sub(r"\s+", "", operands)))
        elif not line.strip():
            body = None
    return functions


def check_body(name, body, isa):
    return (check_x86 if isa == "x86" else check_arm64)(name, body)


def check_arm64(name, body):
    errors = []

    def fail(mnemonic, operands, why):
        errors.append(f"{name}: {why}: {mnemonic} {operands}")

    # Registers that hold the result of an across-lanes reduction, which may go to a general
    # register: any(), all() and bitmask() return a scalar.
    reduced = set()
    for mnemonic, operands in body:
        # Apple's objdump writes the arrangement on the mnemonic: fcmeq.4s v0, v1, v2. Conditional
        # branches (b.ne) split the same way.
        mnemonic, _, arrangement = mnemonic.partition(".")
        from_reduction = any(r in reduced for r in ARM64_FP_REG.findall(operands))
        for pattern, why in ARM64_FORBIDDEN:
            if pattern.search(mnemonic) and not (why.startswith("lane") and from_reduction) \
                    and not (why.startswith("mask") and name in PACK_ALLOWED):
                fail(mnemonic, operands, why)
        if ARM64_CSET.match(mnemonic) and name not in SETCC_ALLOWED:
            fail(mnemonic, operands, "scalar select")
        if ARM64_FLOAT.match(mnemonic) and ARM64_SCALAR_FIRST.match(operands):
            fail(mnemonic, operands, "scalar float arithmetic, compare or conversion")
        if ARM64_MULTIPLY.match(mnemonic) and ARM64_GPR_FIRST.match(operands):
            fail(mnemonic, operands, "scalar multiply")
        if mnemonic in ("fmov", "mov") and ARM64_GPR.search(operands) and ARM64_FP_REG.search(operands) \
                and not from_reduction and not (name in PACK_ALLOWED and ARM64_MASK_MOVE.match(operands)):
            fail(mnemonic, operands, "lane moved through a general register")
        if ARM64_LANE_ACCESS.match(mnemonic) and "}[" in operands:
            fail(mnemonic, operands, "lane moved through a general register")
        if name not in PACK_ALLOWED and (ARM64_NARROW_LANES.search(operands)
                                         or ARM64_NARROW_LANES.search("." + arrangement)):
            fail(mnemonic, operands, "mask narrowed to 16-bit lanes")
        # arm64 writes the first operand; a multi-register load writes every register before
        # its address.
        if ARM64_PAIR_LOAD.match(mnemonic):
            reduced -= set(ARM64_FP_REG.findall(operands.split("[", 1)[0]))
        elif not mnemonic.startswith("st"):
            first = ARM64_FIRST_REG.match(operands)
            if first and ARM64_REDUCTION.match(mnemonic):
                reduced.add(first.group(1))
            elif first:
                reduced.discard(first.group(1))
    return errors


def check_x86(name, body):
    errors = []

    def fail(mnemonic, operands, why):
        errors.append(f"{name}: {why}: {mnemonic} {operands}")

    # Registers whose last write was pslld by 31.
    widened = set()
    for mnemonic, operands in body:
        for pattern, why in X86_FORBIDDEN:
            if pattern.search(mnemonic):
                fail(mnemonic, operands, why)
        if SETCC.match(mnemonic) and name not in SETCC_ALLOWED:
            fail(mnemonic, operands, "scalar select")
        if PACK.match(mnemonic) and name not in PACK_ALLOWED:
            fail(mnemonic, operands, "mask narrowed to 16-bit lanes")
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


def check_functions(functions, isa):
    errors = []
    found = set()
    for name, body in functions.items():
        m = PROBE.match(name)
        if not m:
            continue
        found.add(m.group(1))
        errors += check_body(m.group(1), body, isa)
    for probe in PROBES:
        if probe not in found:
            errors.append(f"probe codegen::{probe} not found")
    return errors


def check_manifest(objdump, manifest):
    objects = [line.strip() for line in Path(manifest).read_text().splitlines() if PROBE_OBJECT in Path(line).name]
    if len(objects) != 1:
        return [f"the manifest names {len(objects)} objects of {PROBE_OBJECT}.cpp"]

    def run(*flags):
        return subprocess.run([objdump, *flags, "-C", objects[0]], capture_output=True, text=True, check=True).stdout

    table = run("-t")
    isa = next((isa for level, isa in LEVELS.items() if f"render::cpu::{level}::" in table), None)
    if isa is None:
        return [f"{objects[0]} has none of the levels {', '.join(LEVELS)}"]
    return check_functions(parse(run("-d", "--no-show-raw-insn"), isa, symbols(table)), isa)


# Excerpts of real probe disassembly, cut to the lines that decide the verdict.
GNU_VECTOR = """
0000000000000000 <render::cpu::N_SSE2::(anonymous namespace)::codegen::compares_f32(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	endbr64
   4:	movups (%rsi),%xmm0
   7:	cmpeqps (%rdi),%xmm0
   b:	movmskps %xmm0,%eax
   e:	movss  0x0(%rip),%xmm6        # 16 <render::cpu::N_SSE2::(anonymous namespace)::codegen::compares_f32(unsigned int const*, unsigned int const*, unsigned int*)+0x16>
  16:	pslld  $0x1f,%xmm1
  1b:	psrad  $0x1f,%xmm2
  20:	pslld  $0x1f,%xmm4
  24:	pand   %xmm5,%xmm4
  28:	psrad  $0x1f,%xmm4
  20:	movd   %eax,%xmm3
  24:	ret

0000000000000000 <render::cpu::N_SSE2::(anonymous namespace)::codegen::reductions(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	movmskps %xmm0,%eax
   3:	setne  %r9b
   7:	packssdw %xmm3,%xmm2
   b:	packsswb %xmm2,%xmm2
   f:	pmovmskb %xmm2,%eax
  13:	ret
"""
GNU_LANES = """
0000000000000000 <render::cpu::N_SSE2::(anonymous namespace)::codegen::compares_f32(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	ucomiss %xmm1,%xmm0
   3:	setnp  %al
   6:	cmovne %edx,%eax
   9:	movd   %xmm0,%eax
   d:	imul   %ecx,%eax
  10:	cvttss2si %xmm0,%eax
  14:	ret
"""
LLVM_NARROWED = """
0000000000000000 <render::cpu::N_SSE2::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)>:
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
0000000000000000 <render::cpu::N_SSE2::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)>:
       0:      	movups	(%rdi), %xmm0
       3:      	cmpltps	%xmm4, %xmm2
       7:      	pcmpgtd	%xmm1, %xmm0
       b:      	shll	$0x4, %ecx
       e:      	movaps	(%rip), %xmm4           # 0x15 <render::cpu::N_SSE2::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)+0x15>
      15:      	retq
"""

# arm64 excerpts in GNU objdump's layout. The vector one is real Clang output; the fmov after
# sminv moves a reduction's result and passes, the one after the ldp reloads the register first.
ARM64_VECTOR = """
0000000000000000 <render::cpu::N_NEON_WITHOUT_AES::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	ldp	q0, q3, [x0]
   4:	movi	v4.4s, #0x8
   8:	fcmgt	v16.4s, v1.4s, v0.4s
   c:	cmge	v6.4s, v6.4s, #0
  10:	smin	v6.4s, v4.4s, v5.4s
  14:	sminv	s6, v6.4s
  18:	fmov	w8, s6
  1c:	tbz	w8, #31, 30 <render::cpu::N_NEON_WITHOUT_AES::(anonymous namespace)::codegen::masks(unsigned int const*, unsigned int const*, unsigned int*)+0x30>
  20:	bit	v0.16b, v1.16b, v4.16b
  24:	stp	q0, q1, [x2, #32]
  28:	fmov	v5.4s, #1.000000000000000000e+00
  2c:	ret

0000000000000030 <render::cpu::N_NEON_WITHOUT_AES::(anonymous namespace)::codegen::reductions(unsigned int const*, unsigned int const*, unsigned int*)>:
  30:	ushl	v0.4s, v0.4s, v3.4s
  34:	addv	s0, v0.4s
  38:	str	s0, [x2]
  3c:	smaxv	s1, v0.4s
  40:	umov	w8, v1.s[0]
  44:	cset	w9, lt
  48:	shrn	v2.8b, v3.8h, #4
  4c:	fmov	x1, d2
  50:	ret
"""
# Apple's objdump on a Mach-O object: the arrangement rides on the mnemonic, and the first function
# hides behind the section's temporary label.
APPLE_SYMBOLS = """
0000000000000000 l     F __TEXT,__text ltmp0
0000000000000000 l     F __TEXT,__text render::cpu::N_NEON_WITHOUT_AES::(anonymous namespace)::codegen::reductions(unsigned int const*, unsigned int const*, unsigned int*)
"""
APPLE_MASK_SYMBOLS = APPLE_SYMBOLS.replace("reductions", "masks")
APPLE_VECTOR = """
Disassembly of section __TEXT,__text:

0000000000000000 <ltmp0>:
       0:      	fcmgt.4s	v3, v4, v3
       4:      	and.16b	v1, v1, v2
       8:      	sminv.4s	s0, v0
       c:      	fmov	w8, s0
      10:      	b.ne	0x0 <ltmp0>
      14:      	ret
"""
APPLE_NARROWED = """
Disassembly of section __TEXT,__text:

0000000000000000 <ltmp0>:
       0:      	uzp1.8h	v0, v1, v2
       4:      	ret
"""
ARM64_LANES = """
0000000000000000 <render::cpu::N_NEON_WITHOUT_AES::(anonymous namespace)::codegen::compares_f32(unsigned int const*, unsigned int const*, unsigned int*)>:
   0:	fcmp	s0, s1
   4:	cset	w8, mi
   8:	csel	w9, w8, w10, ne
   c:	umov	w8, v0.s[1]
  10:	ins	v1.s[1], w8
  14:	sminv	s2, v2.4s
  18:	ldp	q2, q3, [x0]
  1c:	fmov	w9, s2
  20:	mul	w8, w8, w9
  24:	fcvtzs	w8, s0
  28:	xtn	v0.4h, v1.4s
  2c:	ld1	{v0.s}[1], [x8]
  30:	bl	0 <foo>
  34:	ret
"""


def self_test():
    failures = []

    def verdicts(text, isa="x86", names=None):
        out = []
        for name, body in parse(text, isa, names).items():
            out += check_body(PROBE.match(name).group(1), body, isa)
        return out

    def expect_caught(text, isa, mnemonics, what):
        caught = verdicts(text, isa)
        for mnemonic in mnemonics:
            if not any(f": {mnemonic} " in e for e in caught):
                failures.append(f"missed {mnemonic} in {what}")

    if verdicts(GNU_VECTOR):
        failures.append("rejected vector code: " + "; ".join(verdicts(GNU_VECTOR)))
    expect_caught(GNU_LANES, "x86", ("ucomiss", "setnp", "cmovne", "movd", "imul", "cvttss2si"),
                  "lane-by-lane code")
    expect_caught(LLVM_NARROWED, "x86", ("packssdw", "pslld/psrad", "pinsrw", "callq"), "narrowed mask code")
    if verdicts(LLVM_VECTOR):
        failures.append("rejected LLVM vector code: " + "; ".join(verdicts(LLVM_VECTOR)))
    missing = check_functions(parse(LLVM_VECTOR, "x86"), "x86")
    if len(missing) != len(PROBES) - 1 or not all("not found" in e for e in missing):
        failures.append("miscounted the missing probes: " + "; ".join(missing))
    if verdicts(ARM64_VECTOR, "arm64"):
        failures.append("rejected arm64 vector code: " + "; ".join(verdicts(ARM64_VECTOR, "arm64")))
    apple_names = symbols(APPLE_SYMBOLS)
    labels = [PROBE.match(name) for name in parse(APPLE_VECTOR, "arm64", apple_names)]
    if len(labels) != 1 or not labels[0] or labels[0].group(1) != "reductions":
        failures.append("did not name the function behind a temporary label")
    if verdicts(APPLE_VECTOR, "arm64", apple_names):
        failures.append("rejected Apple-layout vector code: " +
                        "; ".join(verdicts(APPLE_VECTOR, "arm64", apple_names)))
    if not any(": uzp1 " in e and "16-bit" in e for e in verdicts(APPLE_NARROWED, "arm64", symbols(APPLE_MASK_SYMBOLS))):
        failures.append("missed an 8h arrangement written on the mnemonic")
    expect_caught(ARM64_LANES, "arm64",
                  ("fcmp", "cset", "csel", "umov", "ins", "fmov", "mul", "fcvtzs", "xtn", "ld1", "bl"),
                  "arm64 lane-by-lane code")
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
