#!/usr/bin/env python3
"""Fetch and verify the fixed scene set listed in tests/scenes/manifest.txt.

  fetch_scenes.py [--set NAME] [--cache DIR] [--strict]

Sample assets come from a sparse, blobless clone of glTF-Sample-Assets at the manifest's commit,
kept in DIR (default $XDG_CACHE_HOME/rasterminal/glTF-Sample-Assets), so later runs fetch only
models added since, and fetching one set keeps the models of the sets fetched before. Every
selected file is checked against its SHA-256. `bench` and `local` scenes cannot be fetched; a
missing one is skipped with a note, or fails the run with --strict.
Prints one `name<TAB>path` line per available scene on stdout.
"""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "tests/scenes/manifest.txt"
SAMPLE_URL = "https://github.com/KhronosGroup/glTF-Sample-Assets.git"


class Scene:
    def __init__(self, line):
        fields = line.split()
        if len(fields) != 6:
            raise ValueError(f"manifest line has {len(fields)} fields, expected 6: {line}")
        self.name, self.source, self.path, self.sha256, options, sets = fields
        self.options = {} if options == "-" else dict(kv.split("=", 1) for kv in options.split(","))
        self.sets = set(sets.split(","))


def read_manifest():
    commit = None
    scenes = []
    for raw in MANIFEST.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("sample-assets "):
            commit = line.split()[1]
            continue
        scenes.append(Scene(line))
    if commit is None:
        raise ValueError("manifest names no sample-assets commit")
    return commit, scenes


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def git(cwd, *args):
    subprocess.run(["git", "-C", str(cwd), *args], check=True, stdout=subprocess.DEVNULL)


def fetch_samples(cache, commit, scenes):
    """Checks out the variant directory of every sample scene at `commit`, adding to what is checked out."""
    dirs = sorted({"Models/" + str(Path(s.path).parent) for s in scenes})
    if not (cache / ".git").exists():
        cache.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", "--sparse",
                        SAMPLE_URL, str(cache)], check=True)
    head = subprocess.run(["git", "-C", str(cache), "rev-parse", "HEAD"], capture_output=True,
                          text=True).stdout.strip()
    if head != commit:
        git(cache, "fetch", "--quiet", "--filter=blob:none", "origin", commit)
    git(cache, "sparse-checkout", "add", *dirs)
    git(cache, "checkout", "--quiet", "--detach", commit)


def resolve(scene, cache):
    if scene.source == "sample":
        return cache / "Models" / scene.path
    if scene.source == "fixture":
        return REPO / "tests/fixtures" / scene.path
    if scene.source == "bench":
        return REPO / "bench" / scene.path
    if scene.source == "local":
        root = os.environ.get("RASTERMINAL_LOCAL_MODELS")
        return Path(root) / scene.path if root else None
    raise ValueError(f"{scene.name}: unknown source {scene.source}")


def main():
    default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    p = argparse.ArgumentParser()
    p.add_argument("--set", help="only scenes in this set (parity, variants, perf, ci, tests)")
    p.add_argument("--cache", type=Path, default=default_cache / "rasterminal/glTF-Sample-Assets")
    p.add_argument("--strict", action="store_true", help="fail when a bench or local scene is missing")
    args = p.parse_args()

    commit, scenes = read_manifest()
    selected = [s for s in scenes if args.set is None or args.set in s.sets]
    samples = [s for s in selected if s.source == "sample"]
    if samples:
        fetch_samples(args.cache, commit, samples)

    errors = []
    for scene in selected:
        path = resolve(scene, args.cache)
        if path is None or not path.exists():
            message = f"{scene.name}: {scene.source} scene not present"
            if scene.source in ("bench", "local") and not args.strict:
                print(message + ", skipped", file=sys.stderr)
            else:
                errors.append(message)
            continue
        actual = sha256(path)
        if actual != scene.sha256:
            errors.append(f"{scene.name}: {path} has SHA-256 {actual}, manifest says {scene.sha256}")
            continue
        print(f"{scene.name}\t{path}")
    for e in errors:
        print(e, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
