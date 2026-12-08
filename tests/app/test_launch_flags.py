#!/usr/bin/env python3
"""The camera launch flags through the real binary: each one changes the first frame.

  test_launch_flags.py --rasterminal BIN [unittest arguments]
"""

import argparse
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests/fixtures/spot_wide.gltf"
TIMEOUT = 300

RASTERMINAL = None


class LaunchFlagsTest(unittest.TestCase):
    def render(self, *args):
        """The PNG bytes of the first frame with `args` added."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "frame.png"
            proc = subprocess.run([str(RASTERMINAL), "--no-config", "--backend", "cpu", "--size", "160x90",
                                   "--output", str(path), *args, str(FIXTURE)], stdin=subprocess.DEVNULL,
                                  capture_output=True, text=True, timeout=TIMEOUT)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return path.read_bytes()

    def test_each_flag_changes_the_first_frame(self):
        default = self.render()
        for flags in (["--view", "top"], ["--yaw", "30"], ["--pitch", "10"], ["--zoom", "2"], ["--fov", "60"],
                      ["--projection", "orthographic"]):
            with self.subTest(flags=flags):
                self.assertNotEqual(self.render(*flags), default)


def main():
    global RASTERMINAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--rasterminal", required=True)
    args, rest = parser.parse_known_args()
    RASTERMINAL = Path(args.rasterminal).resolve()
    unittest.main(argv=[sys.argv[0], *rest])


if __name__ == "__main__":
    main()
