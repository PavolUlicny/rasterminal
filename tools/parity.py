#!/usr/bin/env python3
"""Render the parity scenes and variants on each backend and compare the images.

  parity.py --rasterminal BIN --compare BIN --out DIR
            [--set parity|ci] [--scene NAME ...] [--variant NAME ...]
            [--backends cpu,gpu:0,gpu:1] [--size 320x240] [--cache DIR]
            [--references DIR] [--update-references [--force]]
            [--threads-check] [--baseline-check] [--no-strips-check] [-j N]

Scenes come from tests/scenes/manifest.txt and resolve as tools/fetch_scenes.py resolves them.
The base render runs on every selected scene and each variant on the `variants` scenes plus the
extra scenes its table entry names. The CPU image is compared with each GPU image under the
parity limits and with its reference under the reference limits. Images go to DIR/renders,
difference images to DIR/diff, and the results to DIR/report.md and DIR/report.json.

Every render passes --max-anisotropy 1: anisotropic filtering is implementation-defined, so it
stays out of these comparisons and tests/render/test_texture_sampling.cpp checks it separately.

The strips check runs on every GPU unless --no-strips-check turns it off. A one-frame bench of
each base render reads the transparent nodes the frame needs; when there are any, the base
renders again with RASTERMINAL_GPU_POOL_LIMIT at a third of them, which makes the transparent
passes run in strips. The image must equal the plain one, and a bench with the same
cap must report strips and no truncated frame.

A missing reference fails, unless pending.txt in the reference directory lists the scene as
pending; its renders still run parity. A pending variant does not render at all. A reference
that a pending entry covers fails as stale, whether or not the run selects it.

Exit 0 when everything passed, 1 when a comparison or render failed or a pending entry is stale,
2 on a usage, manifest or pending list error.
"""

import argparse
import concurrent.futures
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_scenes  # noqa: E402

REPO = fetch_scenes.REPO
RENDER_TIMEOUT = 120
STDERR_TAIL_LINES = 20
POOL_HOOK = "RASTERMINAL_GPU_POOL_LIMIT"
# gpu::NODE_BYTES. Another node size moves the cap to another share of the frame's nodes, still
# below all of them.
NODE_BYTES = 24
STRIPS_SHARE = 3
# The start of the note --output prints for a frame that dropped transparent fragments.
TRUNCATED_NOTE = "some transparent layers were dropped"


@dataclass(frozen=True)
class Variant:
    name: str
    flags: tuple
    extra_scenes: tuple = ()


# Every variant. Defaults that are settled in the options table (pbr, culling, the
# gradient background, khronos-neutral, AO off) are the base render; Solid's modes are
# spelled out so each one appears here.
VARIANTS = (
    Variant("style-solid", ("--style", "solid", "--solid-lighting", "studio", "--solid-color", "material")),
    Variant("style-unlit", ("--style", "unlit")),
    Variant("style-wireframe", ("--style", "wireframe")),
    Variant("solid-matcap", ("--style", "solid", "--solid-lighting", "matcap")),
    Variant("solid-neutral", ("--style", "solid", "--solid-color", "neutral")),
    Variant("solid-random", ("--style", "solid", "--solid-color", "random")),
    Variant("inspect-base-color", ("--inspect", "base-color")),
    Variant("inspect-normals", ("--inspect", "normals")),
    Variant("inspect-uv-checker", ("--inspect", "uv-checker")),
    Variant("flat-shading", ("--flat-shading",)),
    Variant("edges", ("--edges",)),
    Variant("back-faces-kept", ("--no-cull",)),
    Variant("back-faces-highlighted", ("--backface-highlight",)),
    Variant("textures-off", ("--no-textures",)),
    Variant("shadows", ("--shadows",), ("LightsPunctualLamp", "spot_wide")),
    # The ground only catches shadows, so without them it draws nothing.
    Variant("ground-color", ("--ground", "--shadows", "--background", "color")),
    Variant("ground-gradient", ("--ground", "--shadows", "--background", "gradient")),
    Variant("ground-environment", ("--ground", "--shadows", "--background", "environment")),
    Variant("ao-on", ("--ao",)),
    Variant("tone-mapping-agx", ("--tone-mapping", "agx")),
    Variant("tone-mapping-aces", ("--tone-mapping", "aces")),
    Variant("tone-mapping-none", ("--tone-mapping", "none")),
    Variant("background-color", ("--background", "color")),
    Variant("background-environment", ("--background", "environment")),
    Variant("transparent-background", ("--transparent-background",)),
    Variant("supersample-2", ("--supersample", "2")),
    Variant("fxaa", ("--fxaa",)),
)


# Scenes whose CPU against GPU spread passes the parity limits only with these, for a measured
# reason. LightsPunctualLamp: RADV and NVIDIA approximate the mip level of diagonal UV gradients,
# which Vulkan allows, and that moves glints on the normal-mapped stem (p99 2.02); with the level
# computed exactly in the shader both fall to p99 0.6. Limits as rasterminal_compare's
# MEAN,P99,SHARE, the parity ones with this scene's p99 raised.
SCENE_PARITY_LIMITS = {"LightsPunctualLamp": "0.2,3.0,0.0003"}


class UsageError(Exception):
    pass


@dataclass(frozen=True)
class Pending:
    kind: str  # scene or variant
    name: str
    work: str  # what completes it, such as an issue number
    reason: str


def read_pending(path, scenes):
    """The entries of a pending list keyed by (kind, name); none when the file does not exist."""
    if not path.is_file():
        return {}
    known = {"scene": {s.name for s in scenes}, "variant": {v.name for v in VARIANTS}}
    entries = {}
    for number, raw in enumerate(path.read_text().splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split(None, 3)
        if len(fields) < 4 or fields[0] not in known:
            raise UsageError(f"{path}:{number}: expected 'scene|variant NAME WORK REASON', got '{line}'")
        entry = Pending(*fields)
        if entry.name not in known[entry.kind]:
            raise UsageError(f"{path}:{number}: no {entry.kind} named {entry.name}")
        if (entry.kind, entry.name) in entries:
            raise UsageError(f"{path}:{number}: {entry.kind} {entry.name} is listed twice")
        entries[(entry.kind, entry.name)] = entry
    return entries


@dataclass(frozen=True)
class Backend:
    tag: str  # in file names: cpu, gpu0, gpu1
    flags: tuple


def parse_backends(text):
    backends = []
    for item in text.split(","):
        if item == "cpu":
            backends.append(Backend("cpu", ("--backend", "cpu")))
        elif re.fullmatch(r"gpu:\d+", item):
            index = item.split(":")[1]
            backends.append(Backend("gpu" + index, ("--backend", "gpu", "--gpu", index)))
        else:
            raise UsageError(f"--backends: '{item}' is neither cpu nor gpu:N")
    tags = [b.tag for b in backends]
    if "cpu" not in tags:
        raise UsageError("--backends must include cpu: every comparison is against the CPU image")
    if len(set(tags)) != len(tags):
        raise UsageError("--backends names a backend twice")
    return backends


def parse_size(text):
    m = re.fullmatch(r"(\d+)x(\d+)", text)
    if not m or int(m.group(1)) == 0 or int(m.group(2)) == 0:
        raise UsageError(f"--size: '{text}' is not WxH")
    return text


def scene_flags(scene):
    """The flags a manifest scene's options add, except camera=scene, which adds one per render."""
    flags = []
    for key, value in scene.options.items():
        if key == "up":
            flags += ["--up", value]
        elif key == "time":
            flags += ["--animation-time", value]
        elif key == "camera":
            if value != "scene":
                raise ValueError(f"{scene.name}: camera={value} is not supported")
        else:
            raise ValueError(f"{scene.name}: unknown option {key}")
    return flags


def render_command(rasterminal, out_path, size, backend, scene_args, variant_flags, model, threads=None):
    # Variant flags come last so the FXAA and supersampling variants override the base.
    cmd = [str(rasterminal), "--no-config", "--output", str(out_path), "--size", size, *backend.flags,
           "--no-fxaa", "--supersample", "1", "--max-anisotropy", "1", *scene_args, *variant_flags]
    if threads is not None:
        cmd += ["-j", str(threads)]
    cmd.append(str(model))
    return cmd


def bench_command(rasterminal, size, backend, scene_args, model):
    """One frame of --bench with the render_command flags that change what the frame draws."""
    return [str(rasterminal), "--no-config", "--bench", "1", "--bench-warmup", "0", "--bench-json",
            "--bench-size", size, *backend.flags, "--no-fxaa", "--supersample", "1", "--max-anisotropy", "1",
            *scene_args, str(model)]


def tail(text):
    lines = text.strip().splitlines()
    return "\n".join(lines[-STDERR_TAIL_LINES:])


@dataclass
class Render:
    path: Path
    cmd: list
    env: dict = None
    error: str = None  # set when the render failed
    stderr: str = ""


def run_command(cmd, env):
    """The finished process, or an error message."""
    merged = os.environ.copy()
    merged.update(env or {})
    try:
        return subprocess.run(cmd, env=merged, capture_output=True, text=True, errors="replace",
                              timeout=RENDER_TIMEOUT), None
    except subprocess.TimeoutExpired as e:
        stderr = e.stderr.decode(errors="replace") if isinstance(e.stderr, bytes) else (e.stderr or "")
        return None, f"timed out after {RENDER_TIMEOUT} s\n{tail(stderr)}".strip()
    except OSError as e:
        return None, f"cannot run: {e}"


def run_render(render):
    render.path.unlink(missing_ok=True)
    proc, render.error = run_command(render.cmd, render.env)
    if proc is None:
        return
    render.stderr = proc.stderr
    if proc.returncode != 0:
        render.error = f"exit {proc.returncode}\n{tail(proc.stderr)}".strip()
    elif not render.path.is_file():
        render.error = f"exit 0 but no image written\n{tail(proc.stderr)}".strip()


@dataclass
class Bench:
    cmd: list
    env: dict = None
    report: dict = None  # the bench JSON
    error: str = None


def run_bench(bench):
    proc, bench.error = run_command(bench.cmd, bench.env)
    if proc is None:
        return
    lines = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not lines:
        bench.error = f"bench exit {proc.returncode}\n{tail(proc.stderr)}".strip()
        return
    try:
        bench.report = json.loads(lines[-1])
    except json.JSONDecodeError:
        bench.error = f"unreadable bench output: {lines[-1]}"


@dataclass
class StripsProbe:
    """A GPU base render, and the bench that reads how many transparent nodes its frame needs."""
    key: str  # as in file names
    scene: str
    backend: Backend
    scene_args: list
    model: Path
    base: Render
    bench: Bench


def strips_failure(bench, render):
    """Why a capped render does not prove the strip path, or None."""
    if bench.error:
        return bench.error
    if bench.report.get("strips", 0) == 0:
        return "the capped pool rendered without strips"
    if bench.report.get("truncated_frames", 0) > 0 or TRUNCATED_NOTE in render.stderr:
        return "a strip of one row overflowed the capped pool"
    return None


@dataclass
class Comparison:
    scene: str  # with the camera as in file names, such as Cameras.cam1
    variant: str
    pair: str  # cpu/gpu0, cpu/reference, cpu/cpu-j3, cpu/cpu-baseline
    a: Render
    b: Render = None  # None for a reference comparison, which reads `reference`
    reference: Path = None
    limits: str = None  # parity, reference, or None to require identical images
    diff: Path = None
    pending: Pending = None  # the entry that says `reference` must not exist yet
    strips: Bench = None  # the capped bench that must report strips, for a strips pair
    stats: dict = field(default_factory=dict)
    result: str = ""
    error: str = ""

    def run(self, compare):
        if self.diff is not None:
            self.diff.unlink(missing_ok=True)
        for r in (self.a, self.b):
            if r is not None and r.error:
                self.result, self.error = "render failed", f"{r.path.name}: {r.error}"
                return
        if self.strips is not None:
            failure = strips_failure(self.strips, self.b)
            if failure:
                self.result, self.error = "fail", failure
                return
        if self.pending is not None:
            if self.reference.is_file():
                p = self.pending
                self.result = "stale pending"
                self.error = f"{self.reference.name} exists, but pending.txt lists {p.kind} {p.name} as waiting for {p.work}"
            else:
                self.result = "pending"
            return
        other = self.b.path if self.b is not None else self.reference
        if self.b is None and not other.is_file():
            self.result = "no reference"
            return
        cmd = [str(compare), str(self.a.path), str(other), "--diff", str(self.diff)]
        if self.limits:
            cmd += ["--limits", self.limits]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        if proc.returncode == 2:
            self.result, self.error = "compare failed", tail(proc.stderr)
            return
        try:
            self.stats = json.loads(proc.stdout)
        except json.JSONDecodeError:
            self.result, self.error = "compare failed", f"unreadable output: {proc.stdout.strip()}"
            return
        if "error" in self.stats:
            self.result, self.error = "fail", self.stats.pop("error")
        elif self.limits:
            self.result = "pass" if self.stats.get("pass") else "fail"
        else:
            self.result = "pass" if self.stats.get("identical") else "fail"

    @property
    def failed(self):
        return self.result not in ("pass", "pending", "replaced")


def select_scenes(args, scenes):
    if args.set == "parity":
        chosen = [s for s in scenes if "parity" in s.sets or "variants" in s.sets]
    else:
        chosen = [s for s in scenes if args.set in s.sets]
    if args.scene:
        names = {s.name for s in chosen}
        unknown = [n for n in args.scene if n not in names]
        if unknown:
            raise UsageError(f"not in the {args.set} set: {', '.join(unknown)}")
        chosen = [s for s in chosen if s.name in args.scene]
    return chosen


def select_variants(args, pending):
    """The selected variants that are not pending, and a note for each pending one."""
    chosen = list(VARIANTS)
    if args.variant:
        names = {v.name for v in VARIANTS}
        unknown = [n for n in args.variant if n not in names]
        if unknown:
            raise UsageError(f"unknown variant: {', '.join(unknown)}")
        chosen = [v for v in VARIANTS if v.name in args.variant]
    available, notes = [], []
    for v in chosen:
        entry = pending.get(("variant", v.name))
        if entry is None:
            available.append(v)
        else:
            notes.append(f"variant {v.name}: not rendered until {entry.work} ({entry.reason})")
    return available, notes


def camera_count(rasterminal, model):
    """The scene's camera count from --info, or an error message."""
    try:
        proc = subprocess.run([str(rasterminal), "--no-config", "--info", str(model)], capture_output=True,
                              text=True, errors="replace", timeout=RENDER_TIMEOUT)
    except (subprocess.TimeoutExpired, OSError) as e:
        return None, f"--info: {e}"
    m = re.search(r"^Cameras: (\d+)", proc.stdout, re.M)
    if proc.returncode != 0 or not m:
        return None, f"--info exit {proc.returncode}, no camera count\n{tail(proc.stderr)}".strip()
    return int(m.group(1)), None


def plan(args, backends, scenes, variants, pending, out):
    """The renders to run and the comparisons to make of them."""
    renders_dir, diff_dir = out / "renders", out / "diff"
    cpu_backend = next(b for b in backends if b.tag == "cpu")
    renders = []
    comparisons = []
    probes = []
    scene_pending = None  # the entry of the scene being planned

    def add_render(name, backend, scene_args, variant_flags, model, threads=None, env=None):
        path = renders_dir / f"{name}.png"
        r = Render(path, render_command(args.rasterminal, path, args.size, backend, scene_args, variant_flags,
                                        model, threads), env)
        renders.append(r)
        return r

    def add_set(scene_key, variant, scene_args, model):
        key = f"{scene_key}.{variant.name}" if variant else scene_key
        variant_name = variant.name if variant else ""
        variant_flags = list(variant.flags) if variant else []
        cpu = add_render(f"{key}.cpu", cpu_backend, scene_args, variant_flags, model)
        for backend in backends:
            if backend is cpu_backend:
                continue
            r = add_render(f"{key}.{backend.tag}", backend, scene_args, variant_flags, model)
            comparisons.append(Comparison(scene_key, variant_name, f"cpu/{backend.tag}", cpu, r,
                                          limits=SCENE_PARITY_LIMITS.get(scene_key.split(".")[0], "parity"),
                                          diff=diff_dir / f"{key}.{backend.tag}.png"))
            if args.strips_check and not variant:
                probes.append(StripsProbe(key, scene_key, backend, scene_args, model, r,
                                          Bench(bench_command(args.rasterminal, args.size, backend, scene_args,
                                                              model))))
        comparisons.append(Comparison(scene_key, variant_name, "cpu/reference", cpu,
                                      reference=args.references / f"{key}.png", limits="reference",
                                      diff=diff_dir / f"{key}.reference.png", pending=scene_pending))
        if variant:
            return
        if args.threads_check:
            for threads in (1, 3, 16):
                r = add_render(f"{key}.cpu-j{threads}", cpu_backend, scene_args, variant_flags, model, threads)
                comparisons.append(Comparison(scene_key, variant_name, f"cpu/cpu-j{threads}", cpu, r,
                                              diff=diff_dir / f"{key}.j{threads}.png"))
        if args.baseline_check:
            r = add_render(f"{key}.cpu-baseline", cpu_backend, scene_args, variant_flags, model,
                           env={"RASTERMINAL_CPU_ISA": "baseline"})
            comparisons.append(Comparison(scene_key, variant_name, "cpu/cpu-baseline", cpu, r,
                                          diff=diff_dir / f"{key}.baseline.png"))

    for scene in scenes:
        model = fetch_scenes.resolve(scene, args.cache)
        base_args = scene_flags(scene)
        scene_pending = pending.get(("scene", scene.name))
        cameras = [None]
        if scene.options.get("camera") == "scene":
            count, error = camera_count(args.rasterminal, model)
            if error or count == 0:
                failed = Render(renders_dir / f"{scene.name}.info", [], error=error or "the scene has no cameras")
                comparisons.append(Comparison(scene.name, "", "cameras", failed))
                continue
            cameras = list(range(count))
        scene_variants = [v for v in variants if "variants" in scene.sets or scene.name in v.extra_scenes]
        for camera in cameras:
            key = scene.name if camera is None else f"{scene.name}.cam{camera}"
            scene_args = base_args + ([] if camera is None else ["--camera", str(camera)])
            for variant in [None, *scene_variants]:
                add_set(key, variant, scene_args, model)
    return renders, comparisons, probes


def parse_shard(text):
    m = re.fullmatch(r"(\d+)/(\d+)", text)
    if not m or int(m[1]) >= int(m[2]):
        raise UsageError(f"--shard: {text} is not INDEX/COUNT with INDEX from 0 to COUNT - 1")
    return int(m[1]), int(m[2])


def take_shard(shard, renders, comparisons, probes):
    """One share of the plan. A scene's variant stays together, since its comparisons share renders."""
    index, count = shard
    groups = list(dict.fromkeys((c.scene, c.variant) for c in comparisons))
    mine = set(groups[index::count])
    comparisons = [c for c in comparisons if (c.scene, c.variant) in mine]
    used = {id(r) for c in comparisons for r in (c.a, c.b)}
    return [r for r in renders if id(r) in used], comparisons, [p for p in probes if id(p.base) in used]


def plan_strips(args, probes, out):
    """The capped renders, their benches and comparisons for the probes whose frame has
    transparent nodes, and a note for each probe without any."""
    renders, benches, comparisons, notes = [], [], [], []
    for p in probes:
        pair = f"{p.backend.tag}/{p.backend.tag}-strips"
        name = f"{p.key}.{p.backend.tag}-strips"
        if p.bench.error:
            failed = Render(out / "renders" / f"{name}.bench", [], error=p.bench.error)
            comparisons.append(Comparison(p.scene, "", pair, failed))
            continue
        nodes = p.bench.report.get("transparent_nodes", 0)
        if nodes == 0:
            notes.append(f"{p.key} on {p.backend.tag}: no transparent fragments, strips not checked")
            continue
        env = {POOL_HOOK: str(max(nodes * NODE_BYTES // STRIPS_SHARE, 1))}
        path = out / "renders" / f"{name}.png"
        r = Render(path, render_command(args.rasterminal, path, args.size, p.backend, p.scene_args, [], p.model), env)
        bench = Bench(bench_command(args.rasterminal, args.size, p.backend, p.scene_args, p.model), env)
        renders.append(r)
        benches.append(bench)
        comparisons.append(Comparison(p.scene, "", pair, p.base, r, diff=out / "diff" / f"{name}.png",
                                      strips=bench))
    return renders, benches, comparisons, notes


def stale_pending(pending, references, planned):
    """A failing comparison for each reference a pending entry covers, except those `planned`
    already compares."""
    stale = []
    for entry in pending.values():
        patterns = [f"{entry.name}.png", f"{entry.name}.*.png"] if entry.kind == "scene" else [f"*.{entry.name}.png"]
        for path in sorted({p for pattern in patterns for p in references.glob(pattern)}):
            if path not in planned:
                stale.append(Comparison(path.stem, "", "pending", None, reference=path, pending=entry))
    return stale


def resolve_scenes(scenes, cache):
    available, notes, missing = [], [], []
    for scene in scenes:
        path = fetch_scenes.resolve(scene, cache)
        if path is not None and path.exists():
            available.append(scene)
        elif scene.source in ("bench", "local"):
            notes.append(f"{scene.name}: {scene.source} scene not present, skipped")
        else:
            missing.append(scene.name)
    if missing:
        raise UsageError(f"missing {', '.join(missing)}; run tools/fetch_scenes.py first")
    return available, notes


def number(value):
    return "" if value is None else f"{value:.4g}"


def write_report(out, comparisons, notes, written):
    ordered = [c for c in comparisons if c.failed] + [c for c in comparisons if not c.failed]
    rows = []
    for c in ordered:
        rows.append({
            "scene": c.scene, "variant": c.variant, "pair": c.pair,
            "mean": c.stats.get("mean"), "p99": c.stats.get("p99"), "share": c.stats.get("share"),
            "max": c.stats.get("max"), "result": c.result,
            "diff": c.diff.relative_to(out).as_posix() if c.diff is not None and c.diff.is_file() else None,
            "error": c.error or None,
        })
    failed = sum(1 for c in comparisons if c.failed)
    (out / "report.json").write_text(json.dumps(
        {"failed": failed, "rows": rows, "notes": notes, "written": [str(p) for p in written]}, indent=1) + "\n")

    lines = ["# Parity report", "", f"{len(rows)} comparisons, {failed} failed.", ""]
    lines += ["| scene | variant | pair | mean | p99 | share | max | result | diff |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for r in rows:
        cells = [r["scene"], r["variant"] or "base", r["pair"], number(r["mean"]), number(r["p99"]),
                 number(r["share"]), number(r["max"]), r["result"], r["diff"] or ""]
        lines.append("| " + " | ".join(cells) + " |")
    errors = [r for r in rows if r["error"]]
    if errors:
        lines += ["", "## Errors"]
        for r in errors:
            lines += ["", f"{r['scene']} {r['variant'] or 'base'} {r['pair']}:", "", "```", r["error"], "```"]
    if notes:
        lines += ["", "## Notes", ""] + [f"- {n}" for n in notes]
    if written:
        lines += ["", "## References written", ""] + [f"- {p}" for p in written]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def update_references(comparisons, references, force):
    """Copies the CPU images whose reference is missing or fails, or every one with `force`; never
    those of pending scenes."""
    written = []
    for c in comparisons:
        if c.pair != "cpu/reference" or c.pending is not None or c.a.error:
            continue
        if force or c.result != "pass":
            references.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(c.a.path, c.reference)
            written.append(c.reference)
            c.result = "replaced"
    return written


def parse_args(argv):
    default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "rasterminal/glTF-Sample-Assets"
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rasterminal", type=Path, required=True, help="the renderer binary")
    p.add_argument("--compare", type=Path, required=True, help="the rasterminal_compare binary")
    p.add_argument("--out", type=Path, required=True, help="directory for renders, diffs and the report")
    p.add_argument("--set", choices=("parity", "ci"), default="parity",
                   help="manifest set; parity also takes the variants scenes (default parity)")
    p.add_argument("--scene", action="append", help="only this scene (repeatable)")
    p.add_argument("--variant", action="append",
                   help="only this variant (repeatable); base renders always run")
    p.add_argument("--backends", default="cpu,gpu:0", help="cpu and gpu:N, comma-separated (default cpu,gpu:0)")
    p.add_argument("--size", default="320x240", help="render size WxH (default 320x240)")
    p.add_argument("--cache", type=Path, default=default_cache, help="glTF-Sample-Assets checkout")
    p.add_argument("--references", type=Path, default=REPO / "tests/reference", help="reference images")
    p.add_argument("--update-references", action="store_true",
                   help="copy CPU images whose reference is missing or fails into --references")
    p.add_argument("--force", action="store_true", help="with --update-references, copy every CPU image")
    p.add_argument("--threads-check", action="store_true",
                   help="also render the CPU base images with -j 1, 3 and 16 and require identical images")
    p.add_argument("--baseline-check", action="store_true",
                   help="also render the CPU base images with RASTERMINAL_CPU_ISA=baseline and require "
                        "identical images")
    p.add_argument("--no-strips-check", action="store_false", dest="strips_check",
                   help="skip rendering the GPU base images again with the transparency pool capped")
    p.add_argument("--shard", default="0/1", metavar="INDEX/COUNT",
                   help="only this share of the comparisons, to split them across machines (default 0/1)")
    p.add_argument("-j", type=int, default=1, dest="jobs", help="renders run at once (default 1)")
    args = p.parse_args(argv)
    if args.force and not args.update_references:
        p.error("--force needs --update-references")
    if args.jobs < 1:
        p.error("-j must be at least 1")
    return args


def main(argv=None):
    try:
        args = parse_args(argv)
    except SystemExit as e:
        return 2 if e.code else 0
    try:
        args.size = parse_size(args.size)
        shard = parse_shard(args.shard)
        backends = parse_backends(args.backends)
        _, manifest = fetch_scenes.read_manifest()
        scenes, notes = resolve_scenes(select_scenes(args, manifest), args.cache)
        pending = read_pending(args.references / "pending.txt", manifest)
        variants, pending_notes = select_variants(args, pending)
        for scene in scenes:
            scene_flags(scene)
    except (UsageError, ValueError, OSError) as e:
        print(f"parity.py: {e}", file=sys.stderr)
        return 2
    for note in notes:
        print(note, file=sys.stderr)
    for scene in scenes:
        entry = pending.get(("scene", scene.name))
        if entry is not None:
            pending_notes.append(f"{scene.name}: no reference until {entry.work} ({entry.reason})")

    out = args.out
    (out / "renders").mkdir(parents=True, exist_ok=True)
    (out / "diff").mkdir(parents=True, exist_ok=True)
    renders, comparisons, probes = plan(args, backends, scenes, variants, pending, out)
    comparisons += stale_pending(pending, args.references, {c.reference for c in comparisons})
    renders, comparisons, probes = take_shard(shard, renders, comparisons, probes)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run_render, renders))
        list(pool.map(run_bench, [p.bench for p in probes]))
        strip_renders, strip_benches, strip_comparisons, strip_notes = plan_strips(args, probes, out)
        list(pool.map(run_render, strip_renders))
        list(pool.map(run_bench, strip_benches))
        comparisons += strip_comparisons
        notes += strip_notes
        list(pool.map(lambda c: c.run(args.compare), comparisons))

    written = []
    if args.update_references:
        written = update_references(comparisons, args.references, args.force)
        for path in written:
            print(f"wrote {path}", flush=True)
    write_report(out, comparisons, notes + pending_notes, written)
    failed = [c for c in comparisons if c.failed]
    print(f"{len(comparisons)} comparisons, {len(failed)} failed; report in {out / 'report.md'}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
