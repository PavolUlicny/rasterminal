#!/usr/bin/env python3
"""Check the shared shading math files against the subset both Slang and C++ compile.

Files: src/render/shaders/shared/*.slang, which hold the formulas both backends use. The rules are
lexical, so they are stricter than the subset where a lexical check cannot tell cases apart: no
`if`, `?:` or loops other than `for`, since the subset forbids branches on per-pixel values and
this check cannot tell a per-pixel value from a constant. Files do not include or import each other; the
including sides list them in order.

  check_shared_math.py [FILE...]   check the given files, or every shared file
  check_shared_math.py --self-test check the checker on built-in good and bad samples
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHARED_DIR = ROOT / "src/render/shaders/shared"

ALIASES = {"real", "real2", "real3", "real4", "mask", "ivec", "uvec", "sint", "sreal"}
STD = {"dot", "cross", "normalize", "length", "sqrt", "rsqrt", "exp", "exp2", "log2", "pow", "min",
       "max", "clamp", "saturate", "lerp", "abs", "sign", "floor", "frac", "smoothstep", "select",
       "asuint", "asfloat"}
KEYWORDS = {"inline", "static", "const", "struct", "return", "for"}
FORBIDDEN_WORDS = {
    "if": "branches", "else": "branches", "switch": "branches", "case": "branches",
    "while": "loops other than for", "do": "loops other than for", "goto": "jumps",
    "break": "jumps", "continue": "jumps",
    "inout": "inout parameters", "out": "out parameters",
    "template": "generics", "typename": "generics", "__generic": "generics",
    "typealias": "type aliases (the including side defines them)",
    "import": "imports", "namespace": "namespaces", "using": "using declarations",
    "matrix": "matrices", "vector": "built-in vector types",
}
BUILTIN_TYPE = re.compile(
    r"^(float|double|half|int|uint|bool|min16float|int64_t|uint64_t)([1-4](x[1-4])?)?$"
    r"|^(Texture|RWTexture|Sampler|SamplerState|StructuredBuffer|RWStructuredBuffer|ByteAddressBuffer)\w*$"
)
SWIZZLE = re.compile(r"\.\s*([xyzwrgba]{2,4}|[rgba])\b")
FLOAT_NO_SUFFIX = re.compile(r"(?<![\w.])(\d+\.\d*|\.\d+|\d+[eE][+-]?\d+)([eE][+-]?\d+)?(?![\w.]*f)")
TOKEN = re.compile(r"[A-Za-z_]\w*|\d[\w.]*(?:[eE][+-]?\d+f?)?|\S")


def strip_comments(text):
    text = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def declared_names(texts):
    names = set()
    for text in texts:
        names.update(re.findall(r"\bstruct\s+(\w+)", text))
        names.update(re.findall(r"\binline\s+[\w:]+\s+(\w+)\s*\(", text))
    return names


def check_text(name, text, known):
    errors = []
    text = strip_comments(text)
    lines = text.split("\n")
    for n, line in enumerate(lines, 1):
        where = f"{name}:{n}"
        if line.lstrip().startswith("#"):
            errors.append(f"{where}: preprocessor lines are not allowed")
            continue
        if "?" in line:
            errors.append(f"{where}: ?: is a branch")
        for m in SWIZZLE.finditer(line):
            errors.append(f"{where}: swizzle .{m.group(1)}: name single components .x .y .z .w only")
        for m in FLOAT_NO_SUFFIX.finditer(line):
            errors.append(f"{where}: floating literal {m.group(0)} needs the f suffix")
        tokens = TOKEN.findall(line)
        for i, tok in enumerate(tokens):
            if tok in FORBIDDEN_WORDS:
                errors.append(f"{where}: {tok}: {FORBIDDEN_WORDS[tok]} are not allowed")
            elif BUILTIN_TYPE.match(tok):
                errors.append(f"{where}: {tok}: use the alias types (real, real3, mask, sint, ...)")
            nxt = tokens[i + 1] if i + 1 < len(tokens) else ""
            prev = tokens[i - 1] if i > 0 else ""
            if nxt == "(" and re.match(r"[A-Za-z_]", tok) and prev not in (".",):
                if tok not in STD | ALIASES | KEYWORDS | known and tok not in FORBIDDEN_WORDS:
                    errors.append(f"{where}: {tok}() is neither in the shared library list nor a shared function")
            if tok == "static" and tokens[i + 1:i + 3] != ["const", "sreal"] and \
                    tokens[i + 1:i + 3] != ["const", "sint"]:
                errors.append(f"{where}: static constants must be static const sreal or static const sint")
    errors += check_functions(name, text)
    return errors


def check_functions(name, text):
    errors = []
    depth = 0
    statement = ""
    line_of = 1
    for ch_index, ch in enumerate(text):
        if ch == "\n":
            line_of += 1
        if depth == 0:
            if ch == "{":
                head = statement.strip()
                if re.search(r"\)\s*$", head) and not head.startswith("struct"):
                    if not re.match(r"inline\b", head):
                        fn = re.search(r"(\w+)\s*\(", head)
                        errors.append(f"{name}:{line_of}: function {fn.group(1) if fn else head} must be inline")
                statement = ""
                depth += 1
                continue
            if ch == ";":
                statement = ""
                continue
            statement += ch
        else:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    statement = ""
    return errors


GOOD = """
// Schlick's Fresnel.
struct Lobe
{
    real3 f0;
    real roughness;
};

static const sreal ONE = 1.0f;

inline real3 fresnel_schlick(real3 f0, real cos_theta)
{
    real m = clamp(ONE - cos_theta, 0.0f, 1.0f);
    real m2 = m * m;
    return f0 + (real3(1.0f, 1.0f, 1.0f) - f0) * (m2 * m2 * m);
}

inline real luminance(real3 c)
{
    return dot(c, real3(0.2126f, 0.7152f, 0.0722f)) + c.x * 0.0f;
}

inline real sum4(real4 v)
{
    real s = 0.0f;
    for (sint i = 0; i < 4; i = i + 1)
    {
        s = s + select(v.x > 0.0f, v.x, 0.0f);
    }
    return s + luminance(real3(v.x, v.y, v.z));
}
"""

BAD = {
    "float type": "inline real f(real x) { float y = x; return y; }",
    "missing inline": "real f(real x) { return x; }",
    "swizzle": "inline real2 f(real3 v) { return v.xy; }",
    "literal suffix": "inline real f(real x) { return x * 0.5; }",
    "branch": "inline real f(real x) { if (x > 0.0f) { return x; } return 0.0f; }",
    "ternary": "inline real f(real x) { return x > 0.0f ? x : 0.0f; }",
    "out param": "inline void f(out real x) { x = 0.0f; }",
    "unknown call": "inline real f(real x) { return sin(x); }",
    "static type": "static const float K = 1.0f;",
    "preprocessor": "#include \"other.slang\"",
    "matrix": "inline real f(float3x3 m) { return 0.0f; }",
}


def self_test():
    failures = []
    errs = check_text("good", GOOD, declared_names([GOOD]))
    if errs:
        failures.append("good sample rejected: " + "; ".join(errs))
    for label, src in BAD.items():
        if not check_text(label, src, declared_names([src])):
            failures.append(f"bad sample accepted: {label}")
    for f in failures:
        print(f)
    print("self-test " + ("failed" if failures else "passed"))
    return 1 if failures else 0


def main(argv):
    if argv[1:] == ["--self-test"]:
        return self_test()
    files = [Path(a) for a in argv[1:]] or sorted(SHARED_DIR.glob("*.slang"))
    texts = {f: f.read_text() for f in files}
    known = declared_names(strip_comments(t) for t in texts.values())
    errors = []
    for f, text in texts.items():
        rel = f.resolve().relative_to(ROOT).as_posix() if f.resolve().is_relative_to(ROOT) else str(f)
        errors += check_text(rel, text, known)
    for e in errors:
        print(e)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
