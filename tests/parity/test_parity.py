#!/usr/bin/env python3
"""Tests of tools/parity.py against a stand-in renderer (fake_rasterminal.py), and of the sample
checkout in tools/fetch_scenes.py against a local repository.

  test_parity.py --compare BIN [--rasterminal BIN] [unittest arguments]

The comparisons use the real rasterminal_compare. The variant table is checked against the real
binary's --help, and that case is skipped without --rasterminal.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(REPO / "tools"))
sys.path.insert(0, str(HERE))
import fake_rasterminal  # noqa: E402
import fetch_scenes  # noqa: E402
import parity  # noqa: E402

COMPARE = None
RASTERMINAL = None

# CIE76 distance from sRGB grey 128 to black: grey is linear 0.215861, so L* = 116 *
# cbrt(0.215861) - 16 = 53.585 with a* = b* = 0, and black is L* = 0.
GREY_TO_BLACK = 53.585


class ParityRunnerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="parity-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.cache = self.tmp / "cache"
        self.references = self.tmp / "reference"
        self.out = self.tmp / "out"
        self.fake = self.make_fake()

    def make_fake(self):
        """An executable that runs fake_rasterminal.py with this interpreter."""
        script = HERE / "fake_rasterminal.py"
        if os.name == "nt":
            path = self.tmp / "fake.cmd"
            path.write_text(f'@"{sys.executable}" "{script}" %*\n')
        else:
            path = self.tmp / "fake"
            path.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
            path.chmod(0o755)
        return path

    def place(self, *names):
        """Empty files where sample scenes resolve; the fake renderer never reads them."""
        _, scenes = fetch_scenes.read_manifest()
        for scene in scenes:
            if scene.name in names:
                path = fetch_scenes.resolve(scene, self.cache)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()

    def pend(self, *entries):
        """Writes a pending list of `entries` beside the references."""
        self.references.mkdir(exist_ok=True)
        (self.references / "pending.txt").write_text("# test list\n" + "".join(e + "\n" for e in entries))

    def run_parity(self, config, *extra):
        log = self.tmp / "log.jsonl"
        log.unlink(missing_ok=True)
        config_path = self.tmp / "config.json"
        config_path.write_text(json.dumps({"log": str(log), **config}))
        env = dict(os.environ, FAKE_RASTERMINAL_CONFIG=str(config_path))
        env.pop("RASTERMINAL_CPU_ISA", None)
        proc = subprocess.run(
            [sys.executable, str(REPO / "tools/parity.py"), "--rasterminal", str(self.fake), "--compare", str(COMPARE),
             "--out", str(self.out), "--cache", str(self.cache), "--references", str(self.references),
             "--size", "4x4", *extra],
            env=env, capture_output=True, text=True)
        report_path = self.out / "report.json"
        report = json.loads(report_path.read_text()) if report_path.exists() else None
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return proc, report, calls

    @staticmethod
    def summary(report):
        return [(r["scene"], r["variant"], r["pair"], r["result"]) for r in report["rows"]]

    def test_gpu_difference_in_one_variant_fails_first(self):
        self.place("DamagedHelmet")
        self.pend("scene DamagedHelmet 4.2 maps")
        rule = {"when": [["--backend", "gpu"], ["--style", "unlit"]], "pixels": [[5, [0, 0, 0, 255]]]}
        proc, report, calls = self.run_parity({"rules": [rule]}, "--scene", "DamagedHelmet", "--variant",
                                              "style-unlit", "--backends", "cpu,gpu:0")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(self.summary(report), [
            ("DamagedHelmet", "style-unlit", "cpu/gpu0", "fail"),
            ("DamagedHelmet", "", "cpu/gpu0", "pass"),
            ("DamagedHelmet", "", "cpu/reference", "pending"),
            ("DamagedHelmet", "style-unlit", "cpu/reference", "pending"),
        ])
        failed = report["rows"][0]
        self.assertAlmostEqual(failed["mean"], GREY_TO_BLACK / 16, delta=0.001)
        self.assertAlmostEqual(failed["max"], GREY_TO_BLACK, delta=0.01)
        self.assertAlmostEqual(failed["p99"], GREY_TO_BLACK, delta=0.01)
        self.assertEqual(failed["share"], 0.0625)
        self.assertEqual(failed["diff"], "diff/DamagedHelmet.style-unlit.gpu0.png")
        self.assertTrue((self.out / failed["diff"]).is_file())
        table = [line for line in (self.out / "report.md").read_text().splitlines() if line.startswith("| Damaged")]
        self.assertIn("| style-unlit | cpu/gpu0 |", table[0])
        self.assertIn("| fail |", table[0])

        model = str(fetch_scenes.resolve(next(s for s in fetch_scenes.read_manifest()[1]
                                              if s.name == "DamagedHelmet"), self.cache))
        output = str(self.out / "renders/DamagedHelmet.style-unlit.gpu0.png")
        self.assertIn(["--no-config", "--output", output, "--size", "4x4", "--backend", "gpu", "--gpu", "0",
                       "--no-fxaa", "--supersample", "1", "--max-anisotropy", "1", "--style", "unlit", model],
                      [c["args"] for c in calls])
        # Two renders of each set and the GPU's strips probe.
        self.assertEqual(len(calls), 5)

    def test_shards_split_the_comparisons_and_renders(self):
        self.pend("scene bump_dome 4.2 bump map", "scene points 5.4 points", "scene spot_wide 4.2 spot")
        run = ("--scene", "bump_dome", "--scene", "points", "--scene", "spot_wide", "--backends", "cpu,gpu:0")
        proc, whole, whole_calls = self.run_parity({}, *run)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        rows, calls = [], []
        for index in range(2):
            proc, report, shard_calls = self.run_parity({}, *run, "--shard", f"{index}/2")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertLess(len(report["rows"]), len(whole["rows"]))
            rows += self.summary(report)
            calls += [c["args"] for c in shard_calls]
        self.assertEqual(sorted(rows), sorted(self.summary(whole)))
        self.assertEqual(sorted(calls), sorted(c["args"] for c in whole_calls))

    def test_bad_shard_is_a_usage_error(self):
        for shard in ("2/2", "0/0", "1", "-1/2"):
            proc, _, _ = self.run_parity({}, f"--shard={shard}")
            self.assertEqual(proc.returncode, 2, shard)
            self.assertIn("--shard", proc.stderr)

    def test_failed_render_fails_its_rows_and_the_run_continues(self):
        # Pending, so a failed render still fails the reference row.
        self.pend("scene bump_dome 4.2 bump map", "scene points 5.4 points")
        rule = {"model": "bump_dome", "exit": 1, "stderr": "fake: device lost"}
        proc, report, calls = self.run_parity({"rules": [rule]}, "--scene", "bump_dome", "--scene", "points",
                                              "--backends", "cpu,gpu:0")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(self.summary(report), [
            ("bump_dome", "", "cpu/gpu0", "render failed"),
            ("bump_dome", "", "cpu/reference", "render failed"),
            ("points", "", "cpu/gpu0", "pass"),
            ("points", "", "cpu/reference", "pending"),
        ])
        self.assertIn("fake: device lost", report["rows"][0]["error"])
        self.assertIn("fake: device lost", (self.out / "report.md").read_text())
        # Two renders and the GPU's strips probe.
        self.assertEqual(sum(1 for c in calls if c["args"][-1].endswith("points.ply")), 3)

    def test_scene_cameras_render_once_each(self):
        self.place("Cameras")
        self.pend("scene Cameras 6.2 scene cameras")
        proc, report, calls = self.run_parity({"cameras": 2}, "--scene", "Cameras", "--backends", "cpu")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        renders = [c["args"] for c in calls if "--output" in c["args"]]
        self.assertEqual(len(renders), 2)
        self.assertEqual([a[a.index("--camera") + 1] for a in renders], ["0", "1"])
        self.assertTrue(any("--info" in c["args"] for c in calls))
        self.assertEqual([r["scene"] for r in report["rows"]], ["Cameras.cam0", "Cameras.cam1"])
        self.assertTrue((self.out / "renders/Cameras.cam1.cpu.png").is_file())

    def test_update_references_replaces_only_failing_ones_unless_forced(self):
        self.references.mkdir()
        close = [fake_rasterminal.GREY] * 16
        close[3] = (130, 128, 128, 255)
        fake_rasterminal.write_png(self.references / "bump_dome.png", 4, 4, close)
        fake_rasterminal.write_png(self.references / "points.png", 4, 4, [(0, 0, 0, 255)] * 16)
        within = (self.references / "bump_dome.png").read_bytes()

        args = ("--scene", "bump_dome", "--scene", "points", "--backends", "cpu", "--update-references")
        proc, report, _ = self.run_parity({}, *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.split(), ["wrote", str(self.references / "points.png")])
        self.assertEqual((self.references / "bump_dome.png").read_bytes(), within)
        rendered = (self.out / "renders/points.cpu.png").read_bytes()
        self.assertEqual((self.references / "points.png").read_bytes(), rendered)

        proc, report, _ = self.run_parity({}, *args, "--force")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(proc.stdout.splitlines()), 2)
        for name in ("bump_dome", "points"):
            rendered = (self.out / f"renders/{name}.cpu.png").read_bytes()
            self.assertEqual((self.references / f"{name}.png").read_bytes(), rendered)

    def test_threads_check_requires_identical_images(self):
        self.pend("scene bump_dome 4.2 bump map")
        rule = {"when": [["-j", "3"]], "pixels": [[0, [129, 128, 128, 255]]]}
        proc, report, calls = self.run_parity({"rules": [rule]}, "--scene", "bump_dome", "--backends", "cpu",
                                              "--threads-check")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(self.summary(report), [
            ("bump_dome", "", "cpu/cpu-j3", "fail"),
            ("bump_dome", "", "cpu/reference", "pending"),
            ("bump_dome", "", "cpu/cpu-j1", "pass"),
            ("bump_dome", "", "cpu/cpu-j16", "pass"),
        ])
        threads = [c["args"][c["args"].index("-j") + 1] for c in calls if "-j" in c["args"]]
        self.assertEqual(sorted(threads), ["1", "16", "3"])

    def test_baseline_check_renders_with_the_baseline_isa(self):
        self.pend("scene points 5.4 points")
        proc, report, calls = self.run_parity({}, "--scene", "points", "--backends", "cpu", "--baseline-check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([c["isa"] for c in calls], [None, "baseline"])
        self.assertIn(("points", "", "cpu/cpu-baseline", "pass"), self.summary(report))

    def test_every_render_turns_anisotropic_filtering_off(self):
        # The limits assume it: anisotropic filtering is implementation-defined.
        self.place("Cameras")
        self.pend("scene Cameras 6.2 scene cameras", "scene points 5.4 points")
        proc, _, calls = self.run_parity({"cameras": 2}, "--scene", "Cameras", "--scene", "points", "--backends",
                                         "cpu,gpu:0", "--threads-check", "--baseline-check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        renders = [c["args"] for c in calls if "--output" in c["args"]]
        self.assertEqual(len(renders), 18)
        for args in renders:
            self.assertTrue(fake_rasterminal.contains(args, ["--max-anisotropy", "1"]), args)

    def test_missing_reference_fails(self):
        proc, report, _ = self.run_parity({}, "--scene", "points", "--backends", "cpu")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(self.summary(report), [("points", "", "cpu/reference", "no reference")])

    def test_pending_scene_without_reference_passes(self):
        self.pend("scene points 5.4 points")
        proc, report, calls = self.run_parity({}, "--scene", "points", "--backends", "cpu,gpu:0")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(self.summary(report), [("points", "", "cpu/gpu0", "pass"),
                                                ("points", "", "cpu/reference", "pending")])
        self.assertIn("points: no reference until 5.4 (points)", report["notes"])
        self.assertIn("points on gpu0: no transparent fragments, strips not checked", report["notes"])
        self.assertEqual(len(calls), 3)

    def strips_run(self, config, *extra):
        self.pend("scene blend_stack 4.3 strips")
        return self.run_parity({"nodes": 300, **config}, "--scene", "blend_stack", "--backends", "cpu,gpu:0", *extra)

    # The frame's 300 nodes cap the pool at 100: the capped render and its bench run with that
    # many bytes.
    def test_strips_check_renders_with_the_pool_capped(self):
        proc, report, calls = self.strips_run({})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn(("blend_stack", "", "gpu0/gpu0-strips", "pass"), self.summary(report))
        capped = [c for c in calls if c["pool"] is not None]
        self.assertEqual([c["pool"] for c in capped], [str(100 * parity.NODE_BYTES)] * 2)
        self.assertEqual(sorted("--output" in c["args"] for c in capped), [False, True])
        self.assertTrue((self.out / "renders/blend_stack.gpu0-strips.png").is_file())

    def test_strips_check_fails(self):
        cases = (
            ("image", {"rules": [{"pooled": True, "pixels": [[0, [0, 0, 0, 255]]]}]}, None),
            ("no strips", {"strips": 0}, "the capped pool rendered without strips"),
            ("truncated bench", {"truncated_frames": 1}, "a strip of one row overflowed the capped pool"),
            ("truncated note", {"rules": [{"pooled": True, "stderr": "note: " + parity.TRUNCATED_NOTE}]},
             "a strip of one row overflowed the capped pool"),
        )
        for name, config, error in cases:
            with self.subTest(name):
                proc, report, _ = self.strips_run(config)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertEqual(self.summary(report)[0], ("blend_stack", "", "gpu0/gpu0-strips", "fail"))
                if error:
                    self.assertEqual(report["rows"][0]["error"], error)

    def test_no_strips_check(self):
        proc, report, calls = self.strips_run({}, "--no-strips-check")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(any("--bench" in c["args"] for c in calls))
        self.assertNotIn("gpu0/gpu0-strips", [r["pair"] for r in report["rows"]])

    def test_pending_scene_with_reference_is_stale(self):
        self.pend("scene points 5.4 points")
        fake_rasterminal.write_png(self.references / "points.png", 4, 4, [fake_rasterminal.GREY] * 16)
        proc, report, _ = self.run_parity({}, "--scene", "points", "--backends", "cpu")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(self.summary(report), [("points", "", "cpu/reference", "stale pending")])
        self.assertIn("pending.txt lists scene points as waiting for 5.4", report["rows"][0]["error"])

    def test_stale_entry_fails_when_its_scene_is_not_selected(self):
        # A reference for a pending variant on a scene the run does not render.
        self.pend("scene points 5.4 points", "variant style-unlit 5.1 Unlit style")
        fake_rasterminal.write_png(self.references / "DamagedHelmet.style-unlit.png", 4, 4,
                                   [fake_rasterminal.GREY] * 16)
        proc, report, _ = self.run_parity({}, "--scene", "points", "--backends", "cpu")
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(self.summary(report), [("DamagedHelmet.style-unlit", "", "pending", "stale pending"),
                                                ("points", "", "cpu/reference", "pending")])

    def test_pending_variant_is_not_rendered(self):
        self.place("DamagedHelmet")
        self.pend("scene DamagedHelmet 4.2 maps", "variant style-unlit 5.1 Unlit style")
        proc, report, calls = self.run_parity({}, "--scene", "DamagedHelmet", "--variant", "style-unlit", "--variant",
                                              "tone-mapping-agx", "--backends", "cpu")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual([r["variant"] for r in report["rows"]], ["", "tone-mapping-agx"])
        self.assertFalse(any("--style" in c["args"] for c in calls))
        self.assertIn("variant style-unlit: not rendered until 5.1 (Unlit style)", report["notes"])

    def test_update_references_skips_pending_scenes(self):
        self.pend("scene points 5.4 points")
        proc, report, _ = self.run_parity({}, "--scene", "points", "--scene", "bump_dome", "--backends", "cpu",
                                          "--update-references", "--force")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(sorted(p.name for p in self.references.iterdir()), ["bump_dome.png", "pending.txt"])

    def test_bad_pending_list_is_a_usage_error(self):
        for entries in (["scene NoSuchScene 4.2 nothing"], ["variant no-such-variant 4.2 nothing"],
                        ["scene points 5.4"], ["object points 5.4 points"],
                        ["scene points 5.4 points", "scene points 5.4 points"]):
            with self.subTest(entries=entries):
                self.pend(*entries)
                proc, _, calls = self.run_parity({}, "--scene", "points", "--backends", "cpu")
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("pending.txt:", proc.stderr)
                self.assertEqual(calls, [])

    def test_committed_pending_list_is_current(self):
        references = REPO / "tests/reference"
        pending = parity.read_pending(references / "pending.txt", fetch_scenes.read_manifest()[1])
        self.assertEqual([c.reference.name for c in parity.stale_pending(pending, references, set())], [])

    def test_missing_sample_scene_is_a_usage_error(self):
        proc, _, calls = self.run_parity({}, "--scene", "DamagedHelmet")
        self.assertEqual(proc.returncode, 2)
        self.assertIn("fetch_scenes.py", proc.stderr)
        self.assertEqual(calls, [])


@unittest.skipIf(os.name == "nt", "update_references.sh is a POSIX shell script")
class UpdateReferencesTest(unittest.TestCase):
    """tools/update_references.sh against a stand-in build directory."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="update-references-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.build = self.tmp / "build"
        self.build.mkdir()
        fake = self.build / "rasterminal"
        fake.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{HERE / "fake_rasterminal.py"}" "$@"\n')
        fake.chmod(0o755)
        (self.build / "rasterminal_compare").symlink_to(COMPARE)
        self.configure()
        self.references = self.tmp / "reference"

    def configure(self, build_type="Release", portable="ON"):
        (self.build / "CMakeCache.txt").write_text(
            f"CMAKE_BUILD_TYPE:STRING={build_type}\nRASTERMINAL_PORTABLE:BOOL={portable}\n")

    def run_script(self, level):
        log = self.tmp / "log.jsonl"
        config = self.tmp / "config.json"
        config.write_text(json.dumps({"log": str(log), "level": level}))
        env = dict(os.environ, FAKE_RASTERMINAL_CONFIG=str(config))
        # The references and cache are this test's, so the script never writes the repository's.
        proc = subprocess.run(["sh", str(REPO / "tools/update_references.sh"), str(self.build), "--scene", "points",
                               "--references", str(self.references), "--cache", str(self.tmp / "cache"),
                               "--size", "4x4"], env=env, capture_output=True, text=True)
        calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
        return proc, calls

    def test_refuses_another_level(self):
        for level in ("SSE4", "SSE2", "NEON", "plain"):
            with self.subTest(level=level):
                proc, calls = self.run_script(level)
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn(f"runs the CPU level '{level}'", proc.stderr)
                self.assertEqual([c for c in calls if "--output" in c["args"]], [])
                self.assertFalse(self.references.exists())

    def test_refuses_another_build(self):
        for settings in ({"build_type": "Debug"}, {"portable": "OFF"}):
            with self.subTest(settings=settings):
                self.configure(**settings)
                proc, calls = self.run_script("AVX2")
                self.assertEqual(proc.returncode, 2, proc.stderr)
                self.assertIn("is not a Release build with RASTERMINAL_PORTABLE=ON", proc.stderr)
                self.assertEqual(calls, [])

    def test_writes_references(self):
        proc, calls = self.run_script("AVX2")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--bench-json", calls[0]["args"])
        self.assertEqual([p.name for p in self.references.iterdir()], ["points.png"])


def read_help():
    """Option names from --help: plain options, the switches shown as --[no-]NAME, the short
    forms, and each word option's values and default."""
    text = subprocess.run([str(RASTERMINAL), "--help"], capture_output=True, text=True, check=True).stdout
    plain, switches, shorts, words = set(), set(), set(), {}
    current = None
    for line in text.splitlines():
        m = re.match(r"  (?:(-\w), |    )--(\[no-\])?([a-z0-9-]+)(.*)", line)
        if m:
            if m.group(1):
                shorts.add(m.group(1))
            (switches if m.group(2) else plain).add(m.group(3))
            current = m.group(3)
            words[current] = m.group(4)
        elif current and line.startswith(" "):
            words[current] += " " + line.strip()
        else:
            current = None
    values = {}
    for name, description in words.items():
        listed = re.search(r"Values: ([^.]*)\.", description)
        default = re.search(r"Default: ([^.]*)\.", description)
        if listed:
            values[name] = (listed.group(1).split(", "), default.group(1) if default else None)
    return plain, switches, shorts, values


class FetchSamplesTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="fetch-scenes-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        source = self.tmp / "source"
        for model in ("A", "B"):
            path = source / "Models" / model / "glTF" / f"{model}.gltf"
            path.parent.mkdir(parents=True)
            path.write_text("{}")
        git = ["git", "-C", str(source), "-c", "user.name=test", "-c", "user.email=test@example.com",
               "-c", "commit.gpgsign=false"]
        subprocess.run(["git", "init", "--quiet", str(source)], check=True)
        # The clone is blobless, as the real one is, which needs filters allowed on this side.
        subprocess.run([*git, "config", "uploadpack.allowFilter", "true"], check=True)
        subprocess.run([*git, "add", "."], check=True)
        subprocess.run([*git, "commit", "--quiet", "-m", "models"], check=True)
        self.commit = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True,
                                     check=True).stdout.strip()
        self.url = source.as_uri()

    def test_fetching_one_set_keeps_another(self):
        cache = self.tmp / "cache"
        a = fetch_scenes.Scene("A sample A/glTF/A.gltf 0 - parity")
        b = fetch_scenes.Scene("B sample B/glTF/B.gltf 0 - perf")
        saved = fetch_scenes.SAMPLE_URL
        fetch_scenes.SAMPLE_URL = self.url
        try:
            fetch_scenes.fetch_samples(cache, self.commit, [b])
            fetch_scenes.fetch_samples(cache, self.commit, [a])
        finally:
            fetch_scenes.SAMPLE_URL = saved
        self.assertTrue(fetch_scenes.resolve(a, cache).is_file())
        self.assertTrue(fetch_scenes.resolve(b, cache).is_file())


class VariantTableTest(unittest.TestCase):
    def setUp(self):
        if RASTERMINAL is None:
            self.skipTest("needs --rasterminal")
        self.plain, self.switches, self.shorts, self.values = read_help()

    def covered(self, *pairs):
        """Whether one variant holds every flag sequence in `pairs`."""
        return any(all(fake_rasterminal.contains(list(v.flags), list(p)) for p in pairs) for v in parity.VARIANTS)

    def test_every_option_value_has_a_variant(self):
        # Each value of these options other than the default, which the base render shows. The
        # Solid modes count only with the Solid style.
        for option in ("style", "inspect", "tone-mapping", "background", "solid-lighting", "solid-color"):
            words, default = self.values[option]
            needs_solid = option.startswith("solid-")
            for word in words:
                if word == default and not needs_solid:
                    continue
                pairs = [("--" + option, word)] + ([("--style", "solid")] if needs_solid else [])
                self.assertTrue(self.covered(*pairs), f"no variant for --{option} {word}")
        for word in self.values["background"][0]:
            self.assertTrue(self.covered(("--ground",), ("--background", word)), f"no ground variant on {word}")
        for flags in (("--flat-shading",), ("--edges",), ("--no-cull",), ("--backface-highlight",),
                      ("--no-textures",), ("--shadows",), ("--ao",), ("--transparent-background",),
                      ("--supersample", "2"), ("--fxaa",)):
            self.assertTrue(self.covered(flags), f"no variant with {' '.join(flags)}")
        shadows = [v for v in parity.VARIANTS if "--shadows" in v.flags]
        self.assertTrue(any({"LightsPunctualLamp", "spot_wide"} <= set(v.extra_scenes) for v in shadows))

    def test_variant_names_are_unique_kebab_case(self):
        names = [v.name for v in parity.VARIANTS]
        self.assertEqual(len(names), len(set(names)))
        for name in names:
            self.assertRegex(name, r"^[a-z0-9]+(-[a-z0-9]+)*$")

    def test_every_flag_is_an_option(self):
        backends = parity.parse_backends("cpu,gpu:1")
        scene = fetch_scenes.Scene("s sample s.glb 0 up=+z,time=1.0,camera=scene parity")
        commands = [parity.render_command("bin", "o.png", "4x4", b, parity.scene_flags(scene) + ["--camera", "0"],
                                          list(v.flags), "m.glb", threads=3)
                    for b in backends for v in parity.VARIANTS]
        commands.append(["--no-config", "--info"])
        for cmd in commands:
            for arg in cmd:
                if not arg.startswith("-"):
                    continue
                name = arg[2:]
                known = (arg in self.shorts or name in self.plain or name in self.switches
                         or (name.startswith("no-") and name[3:] in self.switches))
                self.assertTrue(known, f"{arg} is not in rasterminal --help")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare", type=Path, required=True)
    parser.add_argument("--rasterminal", type=Path)
    options, rest = parser.parse_known_args()
    COMPARE = options.compare.resolve()
    RASTERMINAL = options.rasterminal
    unittest.main(argv=[sys.argv[0], *rest])
