#!/usr/bin/env python3
"""The interactive viewer through the real binary on a pseudo-terminal.

  test_interactive.py --rasterminal BIN [unittest arguments]

A fake terminal answers the startup query, so the presenter is the one the reply advertises. The
binary runs under a minimal job-control shell, as under a real one: a process group without a
parent in its session is orphaned, and the kernel drops Ctrl+Z's stop for those.
"""

import argparse
import fcntl
import os
import re
import select
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import threading
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests/fixtures/spot_wide.gltf"
TIMEOUT = 60

RASTERMINAL = None

SYNC_BEGIN = b"\x1b[?2026h"
SYNC_END = b"\x1b[?2026l"
ALT_ENTER = b"\x1b[?1049h"
ALT_LEAVE = b"\x1b[?1049l"
UPPER_HALF = "▀".encode()
DSR = b"\x1b[5n"

# Synchronized output on, so each frame arrives between SYNC_BEGIN and SYNC_END.
PLAIN_REPLY = b"\x1b[?2026;2$y\x1b[?62;22c\x1b[0n"
# Kitty graphics and a 10x20-pixel cell, then the same.
KITTY_REPLY = b"\x1b_Gi=31;OK\x1b\\\x1b[6;20;10t" + PLAIN_REPLY
# Kitty graphics with SGR pixel mouse reports (mode 1016).
KITTY_PIXEL_MOUSE_REPLY = b"\x1b_Gi=31;OK\x1b\\\x1b[6;20;10t\x1b[?1016;2$y" + PLAIN_REPLY
# Sixel in DA1 with xterm's geometry and register replies, and a 10x20-pixel cell.
SIXEL_REPLY = b"\x1b[6;20;10t\x1b[?2026;2$y\x1b[?62;4;22c\x1b[?2;0;1000;600S\x1b[?1;0;256S\x1b[0n"

# The session leader of the pty. It starts the command in its own foreground process group and
# reports on a pipe: "pid N", "stopped" when the job stops, "exit N" or "signal N" at the end. A
# line "fg" on its command pipe continues a stopped job in the foreground.
JOB_SHELL = r"""
import fcntl, os, signal, sys, termios
report, commands = int(sys.argv[1]), os.fdopen(int(sys.argv[2]))
os.setsid()
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
signal.signal(signal.SIGTTOU, signal.SIG_IGN)
pid = os.fork()
if pid == 0:
    os.setpgid(0, 0)
    os.tcsetpgrp(0, os.getpgrp())
    # A foreground job gets default dispositions, even when this test runs as a background job
    # that inherited SIGINT and SIGQUIT ignored.
    for number in (signal.SIGTTOU, signal.SIGINT, signal.SIGQUIT):
        signal.signal(number, signal.SIG_DFL)
    os.execv(sys.argv[3], sys.argv[3:])
try:
    os.setpgid(pid, pid)
except PermissionError:
    pass  # the child already set its group and called exec
os.tcsetpgrp(0, pid)
os.write(report, b"pid %d\n" % pid)
while True:
    _, status = os.waitpid(pid, os.WUNTRACED)
    if os.WIFSTOPPED(status):
        os.tcsetpgrp(0, os.getpgrp())
        os.write(report, b"stopped\n")
        if commands.readline().strip() == "fg":
            os.tcsetpgrp(0, pid)
            os.killpg(pid, signal.SIGCONT)
        continue
    if os.WIFSIGNALED(status):
        os.write(report, b"signal %d\n" % os.WTERMSIG(status))
    else:
        os.write(report, b"exit %d\n" % os.WEXITSTATUS(status))
    break
"""


def set_size(fd, cols, rows, cell_w=10, cell_h=20):
    fcntl.ioctl(fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, cols * cell_w, rows * cell_h))


def voluntary_switches(pid):
    """How often the main thread of `pid` has blocked, from /proc/<pid>/status."""
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("voluntary_ctxt_switches:"):
            return int(line.split()[1])
    raise AssertionError("no voluntary_ctxt_switches line")


def cpu_seconds(pid):
    """User plus system time of `pid` from /proc/<pid>/stat."""
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


class Viewer:
    """rasterminal on a pty, with the output collected on a thread."""

    def __init__(self, *args, reply=PLAIN_REPLY, cols=80, rows=24, cell=(10, 20)):
        self.master, self.slave = os.openpty()
        set_size(self.slave, cols, rows, *cell)
        self.slave_name = os.ttyname(self.slave)
        self.initial_modes = termios.tcgetattr(self.slave)
        self.reply = reply
        self.output = bytearray()
        # (output length after a read, monotonic time of that read)
        self.arrivals = []
        self.lock = threading.Lock()
        self.answered = False
        self.stop = False
        report_r, report_w = os.pipe()
        command_r, command_w = os.pipe()
        self.report = os.fdopen(report_r)
        self.commands = os.fdopen(command_w, "w")
        self.stderr = tempfile.TemporaryFile()
        env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor")
        env.pop("RASTERMINAL_CPU_ISA", None)
        command = [str(RASTERMINAL), "--no-config", *map(str, args), str(FIXTURE)]
        self.shell = subprocess.Popen([sys.executable, "-c", JOB_SHELL, str(report_w), str(command_r), *command],
                                      stdin=self.slave, stdout=self.slave, stderr=self.stderr, env=env,
                                      pass_fds=(report_w, command_r))
        os.close(report_w)
        os.close(command_r)
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        self.pid = int(self.next_report().split()[1])

    def _read(self):
        while not self.stop:
            ready, _, _ = select.select([self.master], [], [], 0.05)
            if not ready:
                continue
            try:
                data = os.read(self.master, 65536)
            except OSError:
                return
            with self.lock:
                self.output += data
                self.arrivals.append((len(self.output), time.monotonic()))
                answer = not self.answered and DSR in self.output
                self.answered = self.answered or answer
            if answer:
                os.write(self.master, self.reply)

    def modes(self):
        """The terminal modes now. macOS revokes the descriptors of a session's terminal when its
        leader exits, so this opens the device again."""
        fd = os.open(self.slave_name, os.O_RDWR | os.O_NOCTTY)
        try:
            return termios.tcgetattr(fd)
        finally:
            os.close(fd)

    def next_report(self):
        ready, _, _ = select.select([self.report], [], [], TIMEOUT)
        if not ready:
            raise AssertionError("the job shell reported nothing")
        return self.report.readline().strip()

    def size(self):
        with self.lock:
            return len(self.output)

    def arrived(self, mark):
        """When the first byte after `mark` arrived."""
        with self.lock:
            return next(t for end, t in self.arrivals if end > mark)

    def since(self, mark):
        with self.lock:
            return bytes(self.output[mark:])

    def wait_for(self, predicate, mark=0, timeout=TIMEOUT):
        """The output from `mark` once predicate(output) holds."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            out = self.since(mark)
            if predicate(out):
                return out
            time.sleep(0.02)
        raise AssertionError(f"timed out; output from mark: {self.since(mark)[-600:]!r}")

    def frames(self, mark=0):
        """Each synchronized update from `mark`, complete ones only."""
        return re.findall(re.escape(SYNC_BEGIN) + b"(.*?)" + re.escape(SYNC_END), self.since(mark), re.S)

    def wait_frame(self, predicate, mark=0, timeout=TIMEOUT):
        """The first complete frame after `mark` that satisfies predicate."""
        found = []

        def check(_):
            found[:] = [f for f in self.frames(mark) if predicate(f)]
            return bool(found)

        self.wait_for(check, mark, timeout)
        return found[0]

    def send(self, data):
        os.write(self.master, data)

    def finish(self):
        """The job's end as the shell reported it ("exit N" or "signal N")."""
        result = self.next_report()
        self.shell.wait(timeout=TIMEOUT)
        return result

    def error_text(self):
        self.stderr.seek(0)
        return self.stderr.read().decode(errors="replace")

    def close(self):
        if self.shell.poll() is None:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            self.shell.kill()
            self.shell.wait()
        self.stop = True
        self.reader.join()
        for f in (self.report, self.commands, self.stderr):
            f.close()
        os.close(self.master)
        os.close(self.slave)


def gpu_required():
    return os.environ.get("RASTERMINAL_REQUIRE_GPU") == "1"


def image_frame(frame):
    return UPPER_HALF in frame


def kitty_frame(frame):
    return b"\x1b_G" in frame and b"a=T" in frame


class InteractiveTest(unittest.TestCase):
    def start(self, *args, **kwargs):
        viewer = Viewer("--backend", "cpu", *args, **kwargs)
        self.addCleanup(viewer.close)
        return viewer

    def quit(self, viewer):
        viewer.send(b"q")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertEqual(viewer.modes(), viewer.initial_modes)
        # The job can end before the reader thread has drained the pty.
        viewer.wait_for(lambda out: ALT_LEAVE in out)

    def test_session(self):
        viewer = self.start("--graphics", "blocks")
        frame = viewer.wait_frame(image_frame)
        # The HUD is the bottom row; the file name goes to the window title, not the bar.
        self.assertIn(b"\x1b[24;1H", frame)
        self.assertIn(b"? help", frame)
        self.assertIn(b"\x1b]2;spot_wide.gltf\x1b\\", viewer.since(0))
        self.assertIn(ALT_ENTER, viewer.since(0))
        self.quit(viewer)

    # The query advertises kitty graphics, so auto picks it; the image goes away at exit.
    def test_kitty(self):
        viewer = self.start(reply=KITTY_REPLY)
        frame = viewer.wait_frame(kitty_frame)
        self.assertNotIn(UPPER_HALF, frame)
        # 80 columns and 23 rows of 10x20-pixel cells.
        self.assertIn(b"s=800,v=460", frame)
        mark = viewer.size()
        viewer.send(b"q")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertIn(b"a=d,d=I,i=1", viewer.since(mark))

    # Without kitty in the reply, auto takes sixel.
    def test_sixel(self):
        viewer = self.start(reply=SIXEL_REPLY)
        frame = viewer.wait_frame(lambda f: b"\x1bP" in f and b"q" in f)
        self.assertNotIn(UPPER_HALF, frame)
        self.assertNotIn(b"\x1b_G", frame)
        self.quit(viewer)

    # The GPU backend in the loop, on the device the environment selects (VK_DRIVER_FILES).
    def test_gpu(self):
        device = os.environ.get("RASTERMINAL_GPU_DEVICE", "0")
        viewer = Viewer("--backend", "gpu", "--gpu", device, "--graphics", "blocks")
        self.addCleanup(viewer.close)
        start = time.monotonic()
        while not viewer.frames() and viewer.shell.poll() is None and time.monotonic() - start < TIMEOUT:
            time.sleep(0.05)
        if not viewer.frames():
            result = viewer.finish()
            reason = viewer.error_text()
            if result == "exit 1" and "no GPU backend" in reason and not gpu_required():
                self.skipTest(reason.strip())
            self.fail(f"{result}: {reason}")
        viewer.wait_frame(image_frame)
        self.assertNotIn("VUID", viewer.error_text())
        self.quit(viewer)

    def test_explicit_kitty_needs_the_cell_size(self):
        viewer = self.start("--graphics", "kitty", cell=(0, 0))
        self.assertEqual(viewer.finish(), "exit 1")
        self.assertIn("--graphics kitty: the terminal does not report its cell size in pixels", viewer.error_text())
        self.assertEqual(viewer.modes(), viewer.initial_modes)

    # On-demand rendering: once drawn, an idle viewer neither renders nor writes.
    def test_idle(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        time.sleep(0.5)
        mark = viewer.size()
        # macOS has no /proc; the byte count still shows that nothing renders.
        proc = Path(f"/proc/{viewer.pid}/stat").exists()
        before = cpu_seconds(viewer.pid) if proc else 0.0
        time.sleep(2.0)
        if proc:
            used = cpu_seconds(viewer.pid) - before
            self.assertLess(used, 0.04, f"{used:.3f} s of CPU in 2 s idle")
        self.assertEqual(viewer.since(mark), b"")
        self.quit(viewer)

    # The idle loop blocks until something happens instead of waking to look.
    def test_idle_wakeups(self):
        if not Path("/proc/self/status").exists():
            self.skipTest("no /proc")
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        time.sleep(0.5)
        before = voluntary_switches(viewer.pid)
        time.sleep(2.0)
        switches = voluntary_switches(viewer.pid) - before
        self.assertLess(switches, 10, f"{switches} wakeups in 2 s idle")
        self.quit(viewer)

    # A key that renders a frame reaches the terminal without waiting out a polling interval.
    def test_key_latency(self):
        viewer = self.start("--graphics", "blocks", cols=40, rows=12)
        viewer.wait_frame(image_frame)
        for _ in range(3):
            time.sleep(0.3)
            mark = viewer.size()
            sent = time.monotonic()
            viewer.send(b"h")
            viewer.wait_frame(image_frame, mark)
            latency = viewer.arrived(mark) - sent
            self.assertLess(latency, 0.05, f"{latency * 1000:.1f} ms from the key to the first byte")
        self.quit(viewer)

    def test_resize(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        set_size(viewer.slave, 100, 30)
        frame = viewer.wait_frame(image_frame, mark)
        # The image fills the 29 rows above the HUD and the bar moves to the new last row.
        self.assertIn(b"\x1b[29;1H", frame)
        self.assertIn(b"\x1b[30;1H", frame)
        self.assertIn(b"? help", frame)
        self.quit(viewer)

    def test_suspend_and_resume(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        viewer.send(b"\x1a")
        self.assertEqual(viewer.next_report(), "stopped")
        viewer.wait_for(lambda out: ALT_LEAVE in out)
        self.assertEqual(viewer.modes(), viewer.initial_modes)
        mark = viewer.size()
        viewer.commands.write("fg\n")
        viewer.commands.flush()
        viewer.wait_for(lambda out: ALT_ENTER in out, mark)
        # The terminal lost the image, so the whole image comes again, not only changed cells.
        frame = viewer.wait_frame(image_frame, mark)
        self.assertIn(b"\x1b[1;1H", frame)
        self.assertIn(b"\x1b[23;1H", frame)
        self.quit(viewer)

    def test_hide_hud(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"h")
        frame = viewer.wait_frame(image_frame, mark)
        # The image takes the HUD's row.
        self.assertIn(b"\x1b[24;1H", frame)
        self.assertNotIn(b"? help", frame)
        self.quit(viewer)

    # Messages and their expiry redraw the bar alone: no image bytes.
    def test_hud_only_redraw(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"m")
        shown = viewer.wait_frame(lambda f: b"next-style is not available yet" in f, mark)
        self.assertNotIn(UPPER_HALF, shown)
        self.assertEqual(shown.count(b"\x1b[24;1H"), 1)
        self.assertLess(len(shown), 400)
        cleared = viewer.wait_frame(lambda f: b"not available" not in f, mark + viewer.since(mark).find(shown)
                                    + len(shown), timeout=10)
        self.assertNotIn(UPPER_HALF, cleared)
        self.assertIn(b"? help", cleared)
        self.quit(viewer)

    def test_help_screen(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"?")
        help_screen = viewer.wait_frame(lambda f: b"? or Esc closes" in f, mark)
        self.assertIn(b"Orbit left", help_screen)
        mark = viewer.size()
        viewer.send(b"\x1b")
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    def test_no_input(self):
        viewer = self.start("--graphics", "blocks", "--no-input")
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"h")
        time.sleep(0.5)
        self.assertEqual(viewer.since(mark), b"")
        self.quit(viewer)

    # Ctrl+C is SIGINT without the kitty keyboard flags; the viewer restores the terminal and
    # dies of the signal, as the shell expects.
    def test_ctrl_c(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        viewer.send(b"\x03")
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGINT)}")
        viewer.wait_for(lambda out: ALT_LEAVE in out)
        self.assertEqual(viewer.modes(), viewer.initial_modes)

    # A camera key renders a frame with a new image, then the viewer is idle again.
    def test_arrow_renders_once(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        time.sleep(0.3)
        mark = viewer.size()
        viewer.send(b"\x1b[C")
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.3)
        mark = viewer.size()
        time.sleep(1.0)
        self.assertEqual(viewer.since(mark), b"")
        self.quit(viewer)

    def test_mouse(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        time.sleep(0.3)
        mark = viewer.size()
        # SGR left press, two drag steps and the release.
        viewer.send(b"\x1b[<0;40;12M\x1b[<32;44;12M")
        viewer.wait_frame(image_frame, mark)
        viewer.send(b"\x1b[<32;48;14M\x1b[<0;48;14m")
        time.sleep(0.5)
        mark = viewer.size()
        # One wheel step, one frame.
        viewer.send(b"\x1b[<64;40;12M")
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.5)
        self.assertEqual(len([f for f in viewer.frames(mark) if image_frame(f)]), 1)
        self.quit(viewer)

    def drag_image(self, reply, press, drag):
        """The first kitty frame, the last one after a left drag from `press` to `drag` (x, y in
        report units), and whether the viewer turned on pixel reports."""
        viewer = self.start("--graphics", "kitty", reply=reply)
        first = viewer.wait_frame(kitty_frame)
        time.sleep(0.3)
        mark = viewer.size()
        viewer.send(b"\x1b[<0;%d;%dM\x1b[<32;%d;%dM\x1b[<0;%d;%dm" % (*press, *drag, *drag))
        viewer.wait_frame(kitty_frame, mark)
        time.sleep(0.5)
        last = [f for f in viewer.frames(mark) if kitty_frame(f)][-1]
        pixel_reports = b"\x1b[?1016h" in viewer.since(0)
        self.quit(viewer)
        return first, last, pixel_reports

    # Five cells of 10 pixels, reported in cells and then in pixels, turn the camera alike.
    def test_pixel_and_cell_drags_turn_alike(self):
        first, cells, cell_reports_in_pixels = self.drag_image(KITTY_REPLY, (40, 12), (45, 12))
        _, pixels, pixel_reports = self.drag_image(KITTY_PIXEL_MOUSE_REPLY, (395, 230), (445, 230))
        self.assertFalse(cell_reports_in_pixels)
        self.assertTrue(pixel_reports)
        self.assertNotEqual(cells, first)
        self.assertEqual(pixels, cells)

    # Spin is continuous: --max-fps paces it, and O stops the writes. The cap is the bound this
    # checks; macOS CI runners oversleep about threefold, so below it only a stalled spin fails.
    def test_spin(self):
        viewer = self.start("--graphics", "blocks", "--spin", "--max-fps", "30")
        viewer.wait_frame(image_frame)
        time.sleep(1.0)
        mark = viewer.size()
        time.sleep(2.0)
        count = len([f for f in viewer.frames(mark) if image_frame(f)])
        self.assertGreaterEqual(count, 5)
        self.assertLessEqual(count, 62)
        viewer.send(b"o")
        time.sleep(0.3)
        mark = viewer.size()
        time.sleep(1.0)
        self.assertEqual(viewer.since(mark), b"")
        self.quit(viewer)


def main():
    global RASTERMINAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--rasterminal", required=True)
    args, rest = parser.parse_known_args()
    RASTERMINAL = Path(args.rasterminal).resolve()
    unittest.main(argv=[sys.argv[0], *rest])


if __name__ == "__main__":
    main()
