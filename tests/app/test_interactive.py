#!/usr/bin/env python3
"""The interactive viewer through the real binary on a pseudo-terminal.

  test_interactive.py --rasterminal BIN [unittest arguments]

A fake terminal answers the startup query, so the presenter is the one the reply advertises. The
binary runs under a minimal job-control shell, as under a real one: a process group without a
parent in its session is orphaned, and the kernel drops Ctrl+Z's stop for those.
"""

import argparse
import errno
import fcntl
import json
import os
import re
import select
import shutil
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

from test_headless import moving_triangle, read_png, triangle_soup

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
CELL_SIZE_QUERY = b"\x1b[16t"
KITTY_KEYS_PUSH = b"\x1b[>31u\x1b[?u"
KITTY_KEYS_POP = b"\x1b[<u"

# Synchronized output on, so each frame arrives between SYNC_BEGIN and SYNC_END.
PLAIN_REPLY = b"\x1b[?2026;2$y\x1b[?62;22c\x1b[0n"
# Kitty graphics and a 10x20-pixel cell, then the same.
KITTY_REPLY = b"\x1b_Gi=31;OK\x1b\\\x1b[6;20;10t" + PLAIN_REPLY
# Kitty graphics with SGR pixel mouse reports (mode 1016).
KITTY_PIXEL_MOUSE_REPLY = b"\x1b_Gi=31;OK\x1b\\\x1b[6;20;10t\x1b[?1016;2$y" + PLAIN_REPLY
# Sixel in DA1 with xterm's geometry and register replies, and a 10x20-pixel cell.
SIXEL_REPLY = b"\x1b[6;20;10t\x1b[?2026;2$y\x1b[?62;4;22c\x1b[?2;0;1000;600S\x1b[?1;0;256S\x1b[0n"
# The kitty keyboard flags reply before DA1, so the viewer pushes its flags and keys arrive as CSI u.
KITTY_KEYS_REPLY = b"\x1b[?0u" + PLAIN_REPLY
# XTVERSION, which the viewer asks first when TMUX or STY is set but TERM names neither.
VERSION_QUERY = b"\x1b[>q"
TMUX_VERSION_REPLY = b"\x1bP>|tmux 3.4\x1b\\\x1b[0n"
# The left arrow, which turns the view and renders a frame.
TURN = b"\x1b[D"



def leave_bytes(kitty_keys=False):
    """What the viewer sends to leave the terminal with the file name in the title: every mode it
    set undone in reverse. A frame cut short, or a signal, puts its resets first."""
    return (b"\x1b[23;0t\x1b[?1002l\x1b[?1006l\x1b[?1004l\x1b[?25h"
            + (KITTY_KEYS_POP if kitty_keys else b"") + ALT_LEAVE)


def enter_bytes(kitty_keys=False):
    return (ALT_ENTER + (KITTY_KEYS_PUSH if kitty_keys else b"")
            + b"\x1b[?25l\x1b[?1004h\x1b[?1006h\x1b[?1002h\x1b[22;0t\x1b]2;spot_wide.gltf\x1b\\")


LEAVE = leave_bytes()
ENTER = enter_bytes()

# The session leader of the pty. It starts the command in its own foreground process group and
# reports on a pipe: "pid N", "stopped" when the job stops, "exit N" or "signal N" at the end. A
# stopped job waits for a line on its command pipe: "fg" continues it in the foreground, "bg" in
# the background, and "term" sends SIGTERM and then SIGCONT in the background, as a shell's kill
# does.
JOB_SHELL = r"""
import fcntl, os, resource, signal, sys, termios
report, commands = int(sys.argv[1]), os.fdopen(int(sys.argv[2]))
os.setsid()
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
signal.signal(signal.SIGTTOU, signal.SIG_IGN)
pid = os.fork()
if pid == 0:
    try:
        os.setpgid(0, 0)
    except PermissionError:
        # macOS can refuse this once the parent's setpgid below has made the same change.
        if os.getpgrp() != os.getpid():
            raise
    os.tcsetpgrp(0, os.getpgrp())
    # A foreground job gets default dispositions, even when this test runs as a background job
    # that inherited SIGINT and SIGQUIT ignored.
    for number in (signal.SIGTTOU, signal.SIGINT, signal.SIGQUIT):
        signal.signal(number, signal.SIG_DFL)
    # SIGQUIT would leave a core file in the repository.
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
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
        command = commands.readline().strip()
        if command == "fg":
            os.tcsetpgrp(0, pid)
        elif command == "term":
            os.killpg(pid, signal.SIGTERM)
        os.killpg(pid, signal.SIGCONT)
        os.write(report, b"continued\n")
        continue
    if os.WIFSIGNALED(status):
        os.write(report, b"signal %d\n" % os.WTERMSIG(status))
    else:
        os.write(report, b"exit %d\n" % os.WEXITSTATUS(status))
    break
# A shell outlives its job, and macOS revokes the terminal of a session whose leader exits.
commands.read()
"""


# BSD keeps one stop flag for tcflow and Ctrl+S, and the flush that drops an abandoned frame
# clears it, so on macOS a stalled cleanup restarts output another program stopped.
FLUSH_KEEPS_OUTPUT_STOPPED = sys.platform != "darwin"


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


class Terminal:
    """A pty whose output a thread collects, answering the viewer's startup query once with
    `reply`, or each query in turn with a list of replies (None leaves it to the test). `local_flags` are added to the pty's c_lflag and
    `input_flags` to its c_iflag. The reader stops reading once `pause_at` has arrived, as a
    terminal that stopped reading would."""

    def __init__(self, reply, cols, rows, cell, local_flags=0, input_flags=0, pause_at=None):
        self.master, self.slave = os.openpty()
        set_size(self.slave, cols, rows, *cell)
        modes = termios.tcgetattr(self.slave)
        modes[0] |= input_flags
        modes[3] |= local_flags
        termios.tcsetattr(self.slave, termios.TCSANOW, modes)
        # Writes to the slave from outside the session.
        self.probe = os.open(os.ttyname(self.slave), os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
        self.initial_modes = self.modes()
        self.initial_flags = fcntl.fcntl(self.slave, fcntl.F_GETFL)
        self.replies = [] if reply is None else list(reply) if isinstance(reply, list) else [reply]
        self.queries = 0
        self.output = bytearray()
        # (output length after a read, monotonic time of that read)
        self.arrivals = []
        self.lock = threading.Lock()
        self.stop = False
        # Cleared, the reader leaves the output in the pty.
        self.reading = threading.Event()
        self.reading.set()
        self.pause_at = pause_at
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    def _read(self):
        while not self.stop:
            if not self.reading.wait(0.05):
                continue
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
                answers = []
                while self.replies and self.output.count(DSR) > self.queries:
                    self.queries += 1
                    answers.append(self.replies.pop(0))
                if self.pause_at is not None and self.pause_at in self.output:
                    self.pause_at = None
                    self.reading.clear()
            for answer in answers:
                os.write(self.master, answer)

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

    def wait_quiet(self):
        """Returns once nothing has arrived for a second, which a viewer that keeps writing never
        reaches."""
        start = time.monotonic()
        while time.monotonic() < start + TIMEOUT:
            with self.lock:
                last = max(start, self.arrivals[-1][1] if self.arrivals else start)
            if time.monotonic() - last >= 1.0:
                return
            time.sleep(0.02)
        raise AssertionError("the output never paused for a second")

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

    def images(self, mark):
        """The block image frames that arrived after `mark`."""
        return [f for f in self.frames(mark) if image_frame(f)]

    def wait_images(self, count, mark):
        """Waits until `count` block image frames have arrived after `mark`."""
        self.wait_for(lambda _: len(self.images(mark)) >= count, mark)

    def send(self, data):
        os.write(self.master, data)

    def modes(self):
        """The terminal modes now, through the master, which reports the slave's: macOS revokes
        the slave descriptors when the session leader exits. Without PENDIN, which BSD sets
        whenever ICANON turns on and clears at the next read."""
        modes = termios.tcgetattr(self.master)
        modes[3] &= ~termios.PENDIN
        return modes

    def raw(self):
        """Whether the viewer has the pty in its raw mode."""
        modes = self.modes()
        return modes[0] & termios.ICRNL == 0 and modes[3] & (termios.ECHO | termios.ICANON | termios.IEXTEN) == 0

    def pause_output(self):
        """Stops the output as another program would with tcflow, then fills what macOS still
        queues while stopped (Linux refuses the writes at once)."""
        termios.tcflow(self.slave, termios.TCOOFF)
        padding = b"x" * 4096
        end = time.monotonic() + 2
        while time.monotonic() < end:
            try:
                os.write(self.probe, padding)
            except BlockingIOError:
                return
        raise AssertionError("the stopped output kept taking bytes")

    def drained(self, mark):
        """The output from `mark` once the reader has everything written before this call: a
        marker written to the pty now arrives after all of it."""
        marker = b"RASTERMINAL_DRAINED_%d" % self.size()
        os.write(self.probe, marker)
        out = self.wait_for(lambda out: marker in out, mark)
        return out[:out.index(marker)]

    def output_paused(self, mark):
        """Whether the output is still stopped: a write from outside is refused or never shows."""
        marker = b"OUTPUT_MUST_STAY_PAUSED"
        try:
            os.write(self.probe, marker)
        except BlockingIOError:
            return True
        # Shows within this time only if the output runs, so a slow machine errs toward passing.
        time.sleep(0.05)
        return marker not in self.since(mark)

    def release_output(self):
        """Lets the output run again before the session ends: macOS holds the exit of a session
        leader until its terminal output drains."""
        self.reading.set()
        try:
            termios.tcflow(self.slave, termios.TCOON)
        except termios.error:
            pass  # revoked with the session

    def close_terminal(self):
        self.stop = True
        self.reader.join()
        os.close(self.probe)
        os.close(self.master)
        os.close(self.slave)


class Viewer(Terminal):
    """rasterminal on a pty under the job shell."""

    def __init__(self, *args, reply=PLAIN_REPLY, cols=80, rows=24, cell=(10, 20), model=FIXTURE, config=None,
                 env=None, **modes):
        super().__init__(reply, cols, rows, cell, **modes)
        report_r, report_w = os.pipe()
        command_r, command_w = os.pipe()
        self.report = report_r
        self.reports = b""  # read from the pipe, not yet returned as a line
        self.commands = os.fdopen(command_w, "w")
        self.stderr = tempfile.TemporaryFile()
        extra = env or {}
        env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor")
        for name in ("RASTERMINAL_CPU_ISA", "TMUX", "STY"):
            env.pop(name, None)
        env.update(extra)
        config_args = ["--no-config"] if config is None else ["--config", str(config)]
        command = [str(RASTERMINAL), *config_args, *map(str, args), str(model)]
        self.shell = subprocess.Popen([sys.executable, "-c", JOB_SHELL, str(report_w), str(command_r), *command],
                                      stdin=self.slave, stdout=self.slave, stderr=self.stderr, env=env,
                                      pass_fds=(report_w, command_r))
        os.close(report_w)
        os.close(command_r)
        self.pid = int(self.next_report().split()[1])
        self.ended = False

    def wait_for(self, predicate, mark=0, timeout=TIMEOUT):
        try:
            return super().wait_for(predicate, mark, timeout)
        except AssertionError as error:
            state = subprocess.run(["ps", "-o", "stat=,wchan=", "-p", str(self.pid)], capture_output=True, text=True)
            raise AssertionError(f"{error}\nviewer state: {state.stdout.strip()!r}\n"
                                 f"stderr: {self.error_text()[-600:]!r}") from None

    def next_report(self):
        """The next line the job shell wrote. Lines that arrived together stay buffered here,
        where select on the pipe cannot see them, so it waits only when none is."""
        while b"\n" not in self.reports:
            ready, _, _ = select.select([self.report], [], [], TIMEOUT)
            if not ready:
                raise AssertionError("the job shell reported nothing")
            chunk = os.read(self.report, 4096)
            if not chunk:
                line, self.reports = self.reports, b""
                return line.decode().strip()
            self.reports += chunk
        line, _, self.reports = self.reports.partition(b"\n")
        return line.decode().strip()

    def reported(self):
        """Whether next_report would return at once."""
        return b"\n" in self.reports or bool(select.select([self.report], [], [], 0)[0])

    def command(self, line):
        """Continues the stopped job as `line` says (see JOB_SHELL), once SIGCONT is sent."""
        self.commands.write(line + "\n")
        self.commands.flush()
        report = self.next_report()
        if report != "continued":
            raise AssertionError(f"the job shell reported {report!r} for {line!r}")

    def finish(self):
        """The job's end as the shell reported it ("exit N" or "signal N")."""
        result = self.next_report()
        self.ended = True
        return result

    def error_text(self):
        self.stderr.seek(0)
        return self.stderr.read().decode(errors="replace")

    def close(self):
        self.release_output()
        if self.shell.poll() is None:
            # The shell has reaped an ended job, whose pid may be reused.
            if not self.ended:
                try:
                    os.kill(self.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            self.shell.kill()
            self.shell.wait()
        self.close_terminal()
        os.close(self.report)
        for f in (self.commands, self.stderr):
            f.close()


# An interactive shell as the session leader of the pty, with the pipe for the job's pid on fd 3
# (sh redirects single digits only). bash started as sh reads no startup files, so the prompt and
# the modes are its own.
SHELL_LEADER = r"""
import fcntl, os, sys, termios
os.setsid()
fcntl.ioctl(0, termios.TIOCSCTTY, 0)
os.dup2(int(sys.argv[2]), 3)
os.execv(sys.argv[1], ["sh", "-i"])
"""
PROMPT = b"RASTERMINAL_SHELL_READY>"


class Shell(Terminal):
    """A real interactive shell on a pty, which the test types into."""

    def __init__(self, path, reply):
        super().__init__(reply, 80, 24, (10, 20))
        self.pids = os.pipe()
        env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor", PS1=PROMPT.decode())
        for name in ("ENV", "RASTERMINAL_CPU_ISA", "TMUX", "STY"):
            env.pop(name, None)
        self.process = subprocess.Popen([sys.executable, "-c", SHELL_LEADER, path, str(self.pids[1])],
                                        stdin=self.slave, stdout=self.slave, stderr=self.slave, env=env,
                                        pass_fds=(self.pids[1],))
        os.close(self.pids[1])

    def shell_modes(self):
        """The pty's modes while the shell waits in `read`, where line editing leaves them alone."""
        mark = self.size()
        self.send(b"printf '%s%s\\n' RASTERMINAL_ TERMIOS_READY; read -r gate\n")
        self.wait_for(lambda out: b"RASTERMINAL_TERMIOS_READY" in out, mark)
        modes = self.modes()
        mark = self.size()
        self.send(b"\n")
        self.wait_for(lambda out: PROMPT in out, mark)
        return modes

    def launch(self, *args):
        """Starts the viewer as a job that reports its pid on a pipe before exec; the pid."""
        quoted = " ".join("'" + str(a).replace("'", "'\\''") + "'" for a in
                          [RASTERMINAL, "--no-config", "--backend", "cpu", *args, FIXTURE])
        self.send(f"sh -c 'printf \"%s\\n\" \"$$\" >&3; exec \"$@\"' rasterminal {quoted}\n".encode())
        ready, _, _ = select.select([self.pids[0]], [], [], TIMEOUT)
        if not ready:
            raise AssertionError("the job reported no pid")
        return int(os.read(self.pids[0], 64).split()[0])

    def close(self):
        self.release_output()
        if self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait()
        self.close_terminal()
        os.close(self.pids[0])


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

    def assert_restored(self, viewer):
        """The modes and the file status flags of the pty as they were before the viewer."""
        self.assertEqual(viewer.modes(), viewer.initial_modes)
        self.assertEqual(fcntl.fcntl(viewer.slave, fcntl.F_GETFL), viewer.initial_flags)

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
        viewer.wait_for(lambda out: b"a=d,d=I,i=1" in out, mark)

    # Ctrl+Z and a termination signal remove it too, before they leave the alternate screen: some
    # terminals would keep it over the shell.
    def test_kitty_image_goes_with_every_exit(self):
        def removed(viewer, mark):
            out = viewer.wait_for(lambda out: ALT_LEAVE in out, mark)
            self.assertIn(b"a=d,d=I,i=1", out[:out.index(ALT_LEAVE)])

        viewer = self.start(reply=KITTY_REPLY)
        viewer.wait_frame(kitty_frame)
        mark = viewer.size()
        viewer.send(b"\x1a")
        self.assertEqual(viewer.next_report(), "stopped")
        removed(viewer, mark)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_frame(kitty_frame, mark)
        mark = viewer.size()
        os.kill(viewer.pid, signal.SIGTERM)
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGTERM)}")
        removed(viewer, mark)

    # Without kitty in the reply, auto takes sixel.
    def test_sixel(self):
        viewer = self.start(reply=SIXEL_REPLY)
        frame = viewer.wait_frame(lambda f: b"\x1bP" in f and b"q" in f)
        self.assertNotIn(UPPER_HALF, frame)
        self.assertNotIn(b"\x1b_G", frame)
        self.quit(viewer)

    # tmux answers the query for itself, sixel included, whatever the terminal outside shows, and
    # takes a kitty APC as the pane title: inside it auto draws blocks and sends no kitty query.
    def test_multiplexer_takes_blocks(self):
        tmux = {"TMUX": "/tmp/tmux-1000/default,1,0"}
        cases = ((tmux, [TMUX_VERSION_REPLY, SIXEL_REPLY]),
                 ({"STY": "1.pts-0"}, [b"\x1b[0n", SIXEL_REPLY]),
                 ({**tmux, "TERM": "tmux-256color"}, SIXEL_REPLY))
        for env, reply in cases:
            with self.subTest(env=env):
                viewer = self.start(reply=reply, env=env)
                viewer.wait_frame(image_frame)
                self.assertNotIn(b"\x1b_G", viewer.since(0))
                self.assertNotIn(b"\x1bP", viewer.since(0))
                self.assertEqual(VERSION_QUERY in viewer.since(0), "TERM" not in env)
                self.quit(viewer)

    # A terminal window started from inside tmux inherits TMUX, but answers XTVERSION itself.
    def test_inherited_multiplexer_variable(self):
        viewer = self.start(reply=[b"\x1bP>|kitty(0.40.1)\x1b\\\x1b[0n", KITTY_REPLY], env={"TMUX": "/tmp/t,1,0"})
        viewer.wait_frame(kitty_frame)
        self.quit(viewer)

    # A forced protocol the terminal did not answer for still runs, with a warning on the bar.
    def test_forced_protocol_without_its_reply_warns(self):
        cases = ((("--graphics", "sixel"), KITTY_REPLY, b"did not report sixel", {}),
                 (("--graphics", "kitty"), SIXEL_REPLY, b"did not report kitty graphics", {}),
                 (("--graphics", "kitty"), [TMUX_VERSION_REPLY, SIXEL_REPLY], b"not passed through tmux",
                  {"TMUX": "/tmp/t,1,0"}))
        for args, reply, warning, env in cases:
            with self.subTest(args=args, env=env):
                viewer = self.start(*args, reply=reply, env=env)
                viewer.wait_for(lambda out: warning in out)
                self.quit(viewer)
        viewer = self.start("--graphics", "kitty", reply=KITTY_REPLY)
        viewer.wait_frame(kitty_frame)
        time.sleep(0.3)
        self.assertNotIn(b"--graphics", viewer.since(0))
        self.quit(viewer)

    def wait_gpu_frame(self, viewer):
        """Waits for the viewer's first image; skips the test if it ended for want of a device."""
        start = time.monotonic()
        while not viewer.frames() and not viewer.reported() and time.monotonic() - start < TIMEOUT:
            time.sleep(0.05)
        if not viewer.frames():
            result = viewer.finish()
            reason = viewer.error_text()
            if result == "exit 1" and "no GPU backend" in reason and not gpu_required():
                self.skipTest(reason.strip())
            self.fail(f"{result}: {reason}")
        viewer.wait_frame(image_frame)

    # The GPU backend in the loop, on the device the environment selects (VK_DRIVER_FILES).
    def test_gpu(self):
        device = os.environ.get("RASTERMINAL_GPU_DEVICE", "0")
        viewer = Viewer("--backend", "gpu", "--gpu", device, "--graphics", "blocks")
        self.addCleanup(viewer.close)
        self.wait_gpu_frame(viewer)
        self.quit(viewer)
        self.assertNotIn("vulkan error: ", viewer.error_text())
        self.assertNotIn("vulkan warning: ", viewer.error_text())

    def start_gpu(self, *args, lose_after=None, lose_after_uploads=None, **kwargs):
        """The viewer on the GPU with the RASTERMINAL_GPU_LOSE_AFTER hooks given, once it has drawn
        its first frame; skips without a device."""
        device = os.environ.get("RASTERMINAL_GPU_DEVICE", "0")
        env = {}
        if lose_after is not None:
            env["RASTERMINAL_GPU_LOSE_AFTER"] = str(lose_after)
        if lose_after_uploads is not None:
            env["RASTERMINAL_GPU_LOSE_AFTER_UPLOADS"] = str(lose_after_uploads)
        viewer = Viewer("--backend", "gpu", "--gpu", device, "--graphics", "blocks", *args, cols=160, env=env,
                        **kwargs)
        self.addCleanup(viewer.close)
        self.wait_gpu_frame(viewer)
        return viewer

    # The first loss reloads the file on screen into a new device, which draws it again. Each
    # backend renders two frames before the hook loses it; turns render until the first loss.
    def test_device_loss_reloads_on_a_new_device(self):
        viewer = self.start_gpu(lose_after=2)
        lost = b"GPU device lost; reloading on a new device"
        for _ in range(3):
            if lost in viewer.since(0):
                break
            mark = viewer.size()
            viewer.send(TURN)
            viewer.wait_frame(lambda f: True, mark)
        mark = viewer.since(0).index(lost)
        viewer.wait_for(lambda out: b"Reloaded spot_wide.gltf" in out, mark)
        viewer.wait_frame(image_frame, mark)
        mark = viewer.size()
        viewer.send(TURN)
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.3)
        self.assertNotIn(b"reloading on the CPU", viewer.since(0))
        self.assertNotIn(b"CPU backend", viewer.since(0))
        self.quit(viewer)

    # The second loss reloads into the CPU backend, which the bar names, and frames keep coming.
    def test_second_device_loss_goes_to_the_cpu(self):
        viewer = self.start_gpu("--spin", "--max-fps", "30", lose_after=1)
        viewer.wait_for(lambda out: b"GPU device lost; reloading on a new device" in out)
        viewer.wait_for(lambda out: b"GPU device lost; reloading on the CPU" in out)
        viewer.wait_for(lambda out: b"CPU backend: the GPU device was lost twice" in out)
        viewer.wait_images(5, viewer.size())
        self.quit(viewer)

    # A loss while another file loads leaves that load to install into the new backend, rather
    # than reloading the file on screen.
    def test_device_loss_during_a_load(self):
        directory = Path(tempfile.mkdtemp(prefix="interactive-test-"))
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        (directory / "a.gltf").write_text(moving_triangle())
        turned = json.loads(moving_triangle())
        turned["nodes"][0]["rotation"] = [0, 0, 0.7071068, 0.7071068]
        (directory / "b.gltf").write_text(json.dumps(turned))
        viewer = self.start_gpu("--animation", "none", lose_after=1, model=directory)
        mark = viewer.size()
        # One write: the file key starts the load and the turn renders, losing the device, in
        # the same pass.
        viewer.send(b"]" + TURN)
        viewer.wait_for(lambda out: b"GPU device lost; reloading on a new device" in out, mark)
        viewer.wait_for(lambda out: b"\x1b]2;b.gltf" in out, mark)
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.3)
        self.assertNotIn(b"Reloaded", viewer.since(mark))
        self.assertNotIn(b"\x1b]2;a.gltf", viewer.since(mark))
        self.quit(viewer)

    # A loss while a broken file loads: that load installs nothing, so the file on screen loads
    # again into the new device once it fails.
    def test_device_loss_during_a_failing_load(self):
        directory = Path(tempfile.mkdtemp(prefix="interactive-test-"))
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        (directory / "a.gltf").write_text(moving_triangle())
        (directory / "b.gltf").write_text("{")
        viewer = self.start_gpu("--animation", "none", lose_after=1, model=directory)
        mark = viewer.size()
        viewer.send(b"]" + TURN)
        viewer.wait_for(lambda out: b"GPU device lost; reloading on a new device" in out, mark)
        viewer.wait_for(lambda out: b"Reloaded a.gltf" in out, mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # Quitting while the new device is made and the file loads again restores the terminal first
    # and waits for both. The file grows on disk once the viewer shows it, so only the reload is
    # slow; it outlasts the quit even on an Apple M5, which the missing "Reloaded" shows.
    def test_quit_during_device_loss_recovery(self):
        directory = Path(tempfile.mkdtemp(prefix="interactive-test-"))
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)

        def write_soup(count):
            gltf, data = triangle_soup(count, "soup.bin")
            (directory / "soup.gltf").write_text(gltf)
            (directory / "soup.bin").write_bytes(data)

        write_soup(100)
        # Without --no-watch the rewrite starts a reload of its own, which the loss would leave
        # to finish instead of reloading.
        viewer = self.start_gpu("--no-watch", lose_after=1, model=directory / "soup.gltf")
        write_soup(2_000_000)
        mark = viewer.size()
        viewer.send(TURN)
        viewer.wait_for(lambda out: b"GPU device lost" in out, mark)
        self.quit(viewer)
        self.assertNotIn(b"Reloaded", viewer.since(mark))

    # The MiB of GPU memory `model` needs on `device` with its textures at their smallest, from the
    # error a budget of 1 byte gives; each of its parts rounds up.
    def scene_need(self, model, device):
        proc = subprocess.run([str(RASTERMINAL), "--no-config", "--output", str(model.with_suffix(".png")),
                               "--backend", "gpu", "--gpu", device, "--size", "16x8", str(model)],
                              env=dict(os.environ, RASTERMINAL_GPU_MEMORY_BUDGET="1"), capture_output=True,
                              timeout=TIMEOUT)
        err = proc.stderr.decode(errors="replace")
        if b"no GPU backend" in proc.stderr and not gpu_required():
            self.skipTest(err.strip())
        need = re.search(r"the scene needs (\d+) MiB", err)
        self.assertIsNotNone(need, err)
        return int(need.group(1))

    # Under --backend auto, a file the GPU cannot hold goes to a CPU backend that the bar names. The
    # budget is a's need rounded up, which b's extra geometry exceeds by more than the rounding of
    # the four parts.
    def test_upload_falls_back_to_the_cpu(self):
        directory = Path(tempfile.mkdtemp(prefix="interactive-test-"))
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        (directory / "a.gltf").write_text(moving_triangle())
        gltf, data = triangle_soup(400_000, "b.bin")
        (directory / "b.gltf").write_text(gltf)
        (directory / "b.bin").write_bytes(data)
        device = os.environ.get("RASTERMINAL_GPU_DEVICE", "0")
        budget = self.scene_need(directory / "a.gltf", device)
        self.assertGreater(self.scene_need(directory / "b.gltf", device), budget + 4)
        env = {"RASTERMINAL_GPU_MEMORY_BUDGET": str(budget << 20)}
        viewer = Viewer("--backend", "auto", "--gpu", device, "--graphics", "blocks", "--animation", "none",
                        cols=160, env=env, model=directory)
        self.addCleanup(viewer.close)
        viewer.wait_frame(image_frame)
        self.assertNotIn(b"CPU backend", viewer.since(0))
        mark = viewer.size()
        viewer.send(b"]")
        viewer.wait_for(lambda out: b"\x1b]2;b.gltf" in out, mark)
        viewer.wait_for(lambda out: b"CPU backend: the scene needs" in out, mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # A device lost during the startup upload goes on to a new device, and the bar says so. At 0
    # the hook loses every backend's first upload, so the second device is lost too and the CPU
    # draws.
    def test_device_loss_during_the_startup_upload(self):
        viewer = self.start_gpu(lose_after_uploads=0)
        viewer.wait_for(lambda out: b"GPU device lost; continuing on a new device" in out)
        viewer.wait_for(lambda out: b"GPU device lost; continuing on the CPU" in out)
        self.quit(viewer)

    # A device lost during an install's upload: the install goes on to the next backend rather
    # than loading the file again, and the bar shows the loss before "Reloaded". Each backend
    # completes one upload, so the reload's upload loses the first device and the new one takes
    # the scene.
    def test_device_loss_during_a_reload_upload(self):
        viewer = self.start_gpu(lose_after_uploads=1)
        mark = viewer.size()
        viewer.send(b"\x12")
        viewer.wait_for(lambda out: b"GPU device lost; continuing on a new device" in out, mark)
        lost = viewer.since(mark).index(b"GPU device lost; continuing on a new device")
        viewer.wait_for(lambda out: b"Reloaded spot_wide.gltf" in out, mark + lost)
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.3)
        self.assertNotIn(b"CPU backend", viewer.since(0))
        self.quit(viewer)

    # Blocks and sixel composite over nothing, so --transparent-background leaves their image
    # as it is without the flag; kitty receives the alpha.
    def test_transparent_background_reaches_kitty_only(self):
        def image(*args, reply=PLAIN_REPLY):
            viewer = self.start(*args, reply=reply)
            frame = viewer.wait_frame(lambda f: image_frame(f) or b"\x1bP" in f or kitty_frame(f))
            self.quit(viewer)
            if b"\x1bP" in frame:
                return frame[frame.index(b"\x1bP"):frame.index(b"\x1b\\", frame.index(b"\x1bP"))]
            # The HUD starts at the bottom row.
            return frame[:frame.index(b"\x1b[24;1H")]

        for graphics, reply in (("blocks", PLAIN_REPLY), ("sixel", SIXEL_REPLY)):
            with self.subTest(graphics=graphics):
                opaque = image("--graphics", graphics, reply=reply)
                self.assertEqual(image("--graphics", graphics, "--transparent-background", reply=reply), opaque)
        self.assertIn(b"f=24", image("--graphics", "kitty", reply=KITTY_REPLY))
        self.assertIn(b"f=32", image("--graphics", "kitty", "--transparent-background", reply=KITTY_REPLY))

    def test_explicit_kitty_needs_the_cell_size(self):
        viewer = self.start("--graphics", "kitty", cell=(0, 0))
        self.assertEqual(viewer.finish(), "exit 1")
        self.assertIn("--graphics kitty: the terminal does not report its cell size in pixels", viewer.error_text())
        self.assertEqual(viewer.modes(), viewer.initial_modes)

    # On-demand rendering: once drawn, an idle viewer neither renders nor writes, and its loop
    # blocks until something happens instead of waking to look.
    def test_idle(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        viewer.wait_quiet()
        mark = viewer.size()
        # The /proc formats are Linux's (FreeBSD's optional procfs differs, macOS has none); the
        # byte count still shows that nothing renders.
        proc = sys.platform.startswith("linux")
        if proc:
            cpu = cpu_seconds(viewer.pid)
            switches = voluntary_switches(viewer.pid)
        time.sleep(2.0)
        if proc:
            cpu = cpu_seconds(viewer.pid) - cpu
            switches = voluntary_switches(viewer.pid) - switches
            self.assertLess(cpu, 0.04, f"{cpu:.3f} s of CPU in 2 s idle")
            self.assertLess(switches, 10, f"{switches} wakeups in 2 s idle")
        self.assertEqual(viewer.since(mark), b"")
        self.quit(viewer)

    # A key that renders a frame reaches the terminal without waiting out a polling interval.
    def test_key_latency(self):
        viewer = self.start("--graphics", "blocks", cols=40, rows=12)
        viewer.wait_frame(image_frame)
        latencies = []
        # Uneven pauses, so that no interval's wakeups fall right after most keys.
        for pause in (0.2, 0.35, 0.27, 0.45, 0.23, 0.4, 0.31, 0.5):
            time.sleep(pause)
            mark = viewer.size()
            sent = time.monotonic()
            viewer.send(b"h")
            viewer.wait_frame(image_frame, mark)
            latencies.append(viewer.arrived(mark) - sent)
        # The machine can delay a few frames; an interval of 0.2 s or more delays most of them, and
        # test_idle fails for shorter ones.
        self.assertLess(sorted(latencies)[4], 0.05, f"seconds from each key to the first byte: {latencies}")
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
        # Blocks draw no pixels, so nothing asks for the cell size.
        self.assertNotIn(CELL_SIZE_QUERY, viewer.since(mark))
        self.quit(viewer)

    def resize_and_answer(self, viewer, cols, rows, window_cell, answer):
        """Resizes the pty and answers the cell-size request that follows with `answer`
        (width, height), or leaves it unanswered for None. Returns the mark before the resize."""
        mark = viewer.size()
        set_size(viewer.slave, cols, rows, *window_cell)
        viewer.wait_for(lambda out: CELL_SIZE_QUERY in out, mark)
        if answer:
            viewer.send(b"\x1b[6;%d;%dt" % (answer[1], answer[0]))
        return mark

    # A font zoom: the terminal answers the request after SIGWINCH, and the next frame uses the
    # answer, over the window's pixels per cell (which can include padding) and without them.
    def test_cell_size_after_resize(self):
        for window_cell in ((12, 24), (0, 0)):
            with self.subTest(window_cell=window_cell):
                viewer = self.start(reply=KITTY_REPLY, cell=(10, 20) if window_cell[0] else (0, 0))
                viewer.wait_frame(kitty_frame)
                mark = self.resize_and_answer(viewer, 60, 20, window_cell, (11, 22))
                # 60 columns and 19 rows of 11x22-pixel cells.
                viewer.wait_frame(lambda f: kitty_frame(f) and b"s=660,v=418" in f, mark)
                self.quit(viewer)

    def test_sixel_cell_size_after_resize(self):
        viewer = self.start(reply=SIXEL_REPLY)
        viewer.wait_frame(lambda f: b"\x1bP" in f)
        mark = self.resize_and_answer(viewer, 60, 20, (12, 24), (11, 22))
        # 660 pixels across; sixel leaves the last row free and cuts the height to whole bands.
        viewer.wait_frame(lambda f: b'"1;1;660;414' in f, mark)
        self.quit(viewer)

    # WezTerm and iTerm2 answer the sixel geometry with the window's size, so a window that grows
    # asks again and the image follows.
    def test_sixel_limit_after_resize(self):
        geometry_query = b"\x1b[?2;1;0S"
        viewer = self.start(reply=SIXEL_REPLY.replace(b"1000;600S", b"400;200S"))
        viewer.wait_frame(lambda f: b'"1;1;400;198' in f)
        mark = self.resize_and_answer(viewer, 100, 30, (10, 20), (10, 20))
        viewer.wait_for(lambda out: geometry_query in out, mark)
        viewer.send(b"\x1b[?2;0;1000;600S")
        # 29 rows of 20 pixels above the HUD, cut to whole bands.
        viewer.wait_frame(lambda f: b'"1;1;1000;576' in f, mark)
        self.quit(viewer)

    # tmux reports sixel for itself while the viewer draws blocks there, so a resize leaves the
    # sixel limit alone.
    def test_sixel_limit_only_for_sixel(self):
        viewer = self.start("--graphics", "blocks", reply=SIXEL_REPLY.replace(b"1000;600S", b"400;200S"))
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        set_size(viewer.slave, 100, 30, 10, 20)
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.3)
        self.assertNotIn(b"\x1b[?2;1;0S", viewer.since(mark))
        self.quit(viewer)

    # A terminal that does not answer: input and frames keep flowing, and the cell size follows the
    # window's pixels per cell instead of the stale answer from startup.
    def test_silent_terminal_after_resize(self):
        viewer = self.start(reply=KITTY_REPLY)
        viewer.wait_frame(kitty_frame)
        mark = self.resize_and_answer(viewer, 64, 20, (12, 24), None)
        viewer.wait_frame(lambda f: kitty_frame(f) and b"s=768,v=456" in f, mark)
        mark = viewer.size()
        viewer.send(b"h")
        # The image takes the HUD's row.
        viewer.wait_frame(lambda f: kitty_frame(f) and b"s=768,v=480" in f, mark)
        self.quit(viewer)

    # Without window pixels the startup answer is all the viewer knows, so it stays.
    def test_silent_terminal_without_window_pixels(self):
        viewer = self.start(reply=KITTY_REPLY, cell=(0, 0))
        viewer.wait_frame(kitty_frame)
        mark = self.resize_and_answer(viewer, 60, 20, (0, 0), None)
        viewer.wait_frame(lambda f: kitty_frame(f) and b"s=600,v=380" in f, mark)
        self.quit(viewer)

    # A resize past the backend's limit at the launch factor renders at a lower factor with a note
    # instead of failing the render: 410 columns of 10-pixel cells are 4100 pixels, and 4100 * 4
    # passes the CPU backend's 16384 per axis where 4100 * 3 does not.
    def test_resize_refits_the_supersample_factor(self):
        viewer = self.start("--supersample", "4", reply=KITTY_REPLY, rows=4)
        viewer.wait_frame(lambda f: kitty_frame(f) and b"s=800,v=60" in f)
        mark = self.resize_and_answer(viewer, 410, 4, (10, 20), (10, 20))
        viewer.wait_frame(lambda f: kitty_frame(f) and b"s=4100,v=60" in f, mark)
        viewer.wait_for(lambda out: b"--supersample 4 reduced to 3" in out, mark)
        self.quit(viewer)

    def test_suspend_and_resume(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        viewer.send(b"\x1a")
        self.assertEqual(viewer.next_report(), "stopped")
        viewer.wait_for(lambda out: LEAVE in out)
        self.assert_restored(viewer)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_for(lambda out: ENTER in out, mark)
        self.assertTrue(viewer.raw())
        # The terminal lost the image, so the whole image comes again, not only changed cells.
        frame = viewer.wait_frame(image_frame, mark)
        self.assertIn(b"\x1b[1;1H", frame)
        self.assertIn(b"\x1b[23;1H", frame)
        self.quit(viewer)

    # The terminal reports the release of the key that quits before it has read that the viewer is
    # gone. The viewer waits for the terminal's answer and drops everything before it.
    def test_late_key_release_does_not_reach_the_shell(self):
        viewer = self.start("--graphics", "blocks", reply=KITTY_KEYS_REPLY)
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"\x1b[113;1:1u")
        viewer.wait_for(lambda out: DSR in out[out.find(ALT_LEAVE) + 1:] if ALT_LEAVE in out else False, mark)
        self.assertTrue(viewer.raw())
        viewer.send(b"\x1b[113;1:3u")
        time.sleep(0.05)
        viewer.send(b"\x1b[0n")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        # In canonical mode Linux counts complete lines only.
        mode = termios.tcgetattr(viewer.slave)
        raw = list(mode)
        raw[3] &= ~termios.ICANON
        termios.tcsetattr(viewer.slave, termios.TCSANOW, raw)
        waiting = struct.unpack("i", fcntl.ioctl(viewer.slave, termios.FIONREAD, struct.pack("i", 0)))[0]
        termios.tcsetattr(viewer.slave, termios.TCSANOW, mode)
        self.assertEqual(waiting, 0)
        self.assert_restored(viewer)

    # The undo bytes pop one entry of the terminal's keyboard and title stacks; popping again would take
    # what another program pushed.
    def test_signal_while_waiting_for_late_releases_restores_once(self):
        viewer = self.start("--graphics", "blocks", reply=KITTY_KEYS_REPLY)
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"q")
        viewer.wait_for(lambda out: DSR in out[out.find(ALT_LEAVE) + 1:] if ALT_LEAVE in out else False, mark)
        os.killpg(viewer.pid, signal.SIGTERM)
        viewer.finish()
        self.assertEqual(viewer.since(mark).count(ALT_LEAVE), 1)
        self.assertFalse(viewer.raw())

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
        viewer.send(b"v")
        shown = viewer.wait_frame(lambda f: b"This file has no material variants" in f, mark)
        self.assertNotIn(UPPER_HALF, shown)
        self.assertEqual(shown.count(b"\x1b[24;1H"), 1)
        self.assertLess(len(shown), 400)
        cleared = viewer.wait_frame(lambda f: b"material variants" not in f, mark + viewer.since(mark).find(shown)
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
        total = int(re.search(rb"1-23 of (\d+)", help_screen).group(1))
        # Down, Page Down, the wheel and End scroll; Up at the top does nothing.
        for key, first in ((b"\x1b[B", 2), (b"\x1b[6~", 25), (b"\x1b[<65;10;10M", 28),
                           (b"\x1b[F", total - 22)):
            mark = viewer.size()
            viewer.send(key)
            viewer.wait_frame(lambda f, first=first: f"{first}-{first + 22} of {total}".encode() in f, mark)
        mark = viewer.size()
        viewer.send(b"\x1b[H\x1b[A")
        viewer.wait_frame(lambda f: b"1-23 of" in f, mark)
        time.sleep(0.3)
        self.assertEqual([f for f in viewer.frames(mark) if b"1-23 of" not in f], [])
        mark = viewer.size()
        viewer.send(b"\x1b")
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # A key.<action> line in the config file replaces the action's default key, on the help screen
    # too.
    def test_rebinding(self):
        directory = Path(tempfile.mkdtemp(prefix="interactive-test-"))
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        config = directory / "config"
        config.write_text("key.toggle-hud = z\nkey.help = f1\n")
        viewer = self.start("--graphics", "blocks", config=config)
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"h")
        time.sleep(0.5)
        self.assertEqual(viewer.frames(mark), [])
        viewer.send(b"z")
        frame = viewer.wait_frame(image_frame, mark)
        self.assertNotIn(b"? help", frame)
        mark = viewer.size()
        # The Interface section is on the last page.
        viewer.send(b"\x1bOP\x1b[F")
        help_screen = viewer.wait_frame(lambda f: b"Hide or show the HUD" in f, mark)
        self.assertIn(b"F1 or Esc closes", help_screen)
        self.assertRegex(help_screen, rb"Z(\x1b\[[0-9;]*m| )*Hide or show the HUD")
        viewer.send(b"\x1b")
        self.quit(viewer)

    # The bar's hints name the keys as bound.
    def test_hints_name_bound_keys(self):
        directory = Path(tempfile.mkdtemp(prefix="interactive-test-"))
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        config = directory / "config"
        config.write_text("key.help = /\nkey.toggle-play = p\n")
        model = directory / "moving.gltf"
        model.write_text(moving_triangle())
        viewer = self.start("--graphics", "blocks", config=config, model=model)
        viewer.wait_for(lambda out: b"1 animation, P plays" in out and b"/ help" in out)
        self.quit(viewer)

    def test_no_input(self):
        viewer = self.start("--graphics", "blocks", "--no-input")
        frame = viewer.wait_frame(image_frame)
        # ? does nothing here, so the bar does not offer it.
        self.assertIn(b"\x1b[24;1H", frame)
        self.assertNotIn(b"? help", frame)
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

    # Under the kitty keyboard flags Ctrl+Z and Ctrl+C arrive as keys instead of signals; both
    # work with and without the flags and --no-input. The flags come off for the shell while the
    # viewer is stopped and go back on when it resumes.
    def test_suspend_everywhere(self):
        for kitty_keys in (False, True):
            for no_input in (False, True):
                for ctrl_c in (False, True):
                    with self.subTest(kitty_keys=kitty_keys, no_input=no_input, ctrl_c=ctrl_c):
                        self.suspend_and_end(kitty_keys, no_input, ctrl_c)

    def suspend_and_end(self, kitty_keys, no_input, ctrl_c):
        flags = ["--no-input"] if no_input else []
        viewer = self.start("--graphics", "blocks", *flags, reply=KITTY_KEYS_REPLY if kitty_keys else PLAIN_REPLY)
        viewer.wait_frame(image_frame)
        self.assertEqual(KITTY_KEYS_PUSH in viewer.since(0), kitty_keys)
        mark = viewer.size()
        viewer.send(b"\x1b[122;5u" if kitty_keys else b"\x1a")
        self.assertEqual(viewer.next_report(), "stopped")
        left = viewer.wait_for(lambda out: ALT_LEAVE in out, mark)
        self.assertEqual(KITTY_KEYS_POP in left, kitty_keys)
        self.assertEqual(viewer.modes(), viewer.initial_modes)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_frame(image_frame, mark)
        self.assertEqual(KITTY_KEYS_PUSH in viewer.since(mark), kitty_keys)
        if not ctrl_c:
            viewer.send(b"\x1b[113;1;113u" if kitty_keys else b"q")
            self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        elif kitty_keys:
            viewer.send(b"\x1b[99;5u")
            self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        else:
            viewer.send(b"\x03")
            self.assertEqual(viewer.finish(), f"signal {int(signal.SIGINT)}")
        viewer.wait_for(lambda out: ALT_LEAVE in out, mark)
        self.assertEqual(viewer.modes(), viewer.initial_modes)

    # A camera key renders a frame with a new image, then the viewer is idle again.
    def test_arrow_renders_once(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        viewer.wait_quiet()
        mark = viewer.size()
        viewer.send(b"\x1b[C")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        self.assertEqual(len(viewer.frames(mark)), 1)
        self.quit(viewer)

    def test_mouse(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        time.sleep(0.3)
        mark = viewer.size()
        # SGR left press, two drag steps and the release.
        viewer.send(b"\x1b[<0;40;12M\x1b[<32;44;12M")
        viewer.wait_frame(image_frame, mark)
        mark = viewer.size()
        viewer.send(b"\x1b[<32;48;14M\x1b[<0;48;14m")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        mark = viewer.size()
        # One wheel step, one frame.
        viewer.send(b"\x1b[<64;40;12M")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        self.assertEqual(len(viewer.frames(mark)), 1)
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
        viewer.wait_quiet()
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

    # Spin is continuous: --max-fps paces it, and O stops the writes. A loaded machine draws fewer
    # frames than the cap, so below it only a stalled spin fails.
    def test_spin(self):
        viewer = self.start("--graphics", "blocks", "--spin", "--max-fps", "30")
        viewer.wait_frame(image_frame)
        start = time.monotonic()
        mark = viewer.size()
        time.sleep(2.0)
        count = len(viewer.images(mark))
        self.assertLessEqual(count, 30 * (time.monotonic() - start) + 3)
        viewer.wait_images(5, mark)
        viewer.send(b"o")
        viewer.wait_quiet()
        self.quit(viewer)

    # With the HUD on the only row there is no image to render, so spin writes nothing and the
    # loop sleeps rather than redrawing the bar.
    def test_spin_without_room_for_the_image_is_idle(self):
        viewer = self.start("--graphics", "blocks", "--spin", "--max-fps", "30", rows=1)
        viewer.wait_frame(lambda f: True)
        viewer.wait_quiet()
        if sys.platform.startswith("linux"):
            before = cpu_seconds(viewer.pid)
            time.sleep(1.0)
            used = cpu_seconds(viewer.pid) - before
            self.assertLess(used, 0.04, f"{used:.3f} s of CPU in 1 s idle")
        self.quit(viewer)

    # An animated file opens still, in its own pose, and the bar offers Space. A playing animation
    # draws frames by itself; Space pauses it and `.` steps one frame.
    def test_playback(self):
        model = Path(tempfile.mkdtemp(prefix="interactive-test-")) / "moving.gltf"
        self.addCleanup(shutil.rmtree, model.parent, ignore_errors=True)
        model.write_text(moving_triangle())
        viewer = self.start("--graphics", "blocks", "--max-fps", "30", model=model)
        viewer.wait_frame(image_frame)
        viewer.wait_for(lambda out: b"1 animation, Space plays" in out)
        viewer.wait_quiet()
        mark = viewer.size()
        viewer.send(b" ")
        viewer.wait_images(3, mark)
        viewer.send(b" ")
        viewer.wait_quiet()
        mark = viewer.size()
        viewer.send(b".")
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # --play starts the animation at launch.
    def test_play_flag(self):
        model = Path(tempfile.mkdtemp(prefix="interactive-test-")) / "moving.gltf"
        self.addCleanup(shutil.rmtree, model.parent, ignore_errors=True)
        model.write_text(moving_triangle())
        viewer = self.start("--graphics", "blocks", "--max-fps", "30", "--play", model=model)
        viewer.wait_frame(image_frame)
        viewer.wait_images(3, viewer.size())
        self.quit(viewer)

    # With release events a held movement key moves the first-person camera frame after frame until
    # its release.
    def test_first_person_held_keys(self):
        viewer = self.start("--graphics", "blocks", "--max-fps", "30", reply=KITTY_KEYS_REPLY)
        viewer.wait_frame(image_frame)
        viewer.send(b"\x1b[?31u")
        mark = viewer.size()
        viewer.send(b"\x1b[9u\x1b[9;1:3u")
        # Only the near plane moves, so the blocks may not change; the bar shows the mode.
        viewer.wait_for(lambda out: b"Walk 1x" in out, mark)
        mark = viewer.size()
        viewer.send(b"\x1b[119;1:1;119u")
        viewer.wait_images(5, mark)
        viewer.send(b"\x1b[119;1:3u")
        viewer.wait_quiet()
        viewer.send(b"\x1b[113;1;113u")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())

    # Terminals that answer the flags query but send keys without releases: zellij takes only the
    # first flag, Neovim's terminal reports all of them and sends no release, and a paste comes as
    # plain bytes even where releases work. A tap moves one step instead of starting a move that
    # never ends.
    def test_first_person_tap_without_releases(self):
        cases = (
            (b"1", b"\x1b[9;1:3u", b"\x1b[119u"),
            (b"31", b"", b"\x1b[119u"),
            (b"31", b"\x1b[9;1:3u", b"w"),
        )
        for flags, release, tap in cases:
            with self.subTest(flags=flags, release=release, tap=tap):
                viewer = self.start("--graphics", "blocks", "--max-fps", "30", reply=KITTY_KEYS_REPLY)
                viewer.wait_frame(image_frame)
                viewer.send(b"\x1b[?" + flags + b"u")
                mark = viewer.size()
                viewer.send(b"\x1b[9u" + release)
                viewer.wait_for(lambda out: b"Walk 1x" in out, mark)
                time.sleep(0.3)
                viewer.send(tap)
                viewer.wait_quiet()
                self.quit(viewer)

    # A paste arrives as plain bytes, after which a release may never come; the move must not
    # outlive it.
    def test_first_person_plain_key_ends_the_move(self):
        viewer = self.start("--graphics", "blocks", "--max-fps", "30", reply=KITTY_KEYS_REPLY)
        viewer.wait_frame(image_frame)
        viewer.send(b"\x1b[?31u")
        mark = viewer.size()
        viewer.send(b"\x1b[9u\x1b[9;1:3u")
        viewer.wait_for(lambda out: b"Walk 1x" in out, mark)
        mark = viewer.size()
        viewer.send(b"\x1b[119;1:1;119u")
        viewer.wait_images(3, mark)
        viewer.send(b"e")
        viewer.wait_quiet()
        viewer.send(b"\x1b[113;1;113u")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())

    # A key let go in another window sends no release, so losing focus stops the move.
    def test_first_person_stops_on_focus_out(self):
        viewer = self.start("--graphics", "blocks", "--max-fps", "30", reply=KITTY_KEYS_REPLY)
        viewer.wait_frame(image_frame)
        viewer.send(b"\x1b[?31u")
        mark = viewer.size()
        viewer.send(b"\x1b[9u\x1b[9;1:3u")
        viewer.wait_for(lambda out: b"Walk 1x" in out, mark)
        mark = viewer.size()
        viewer.send(b"\x1b[119;1:1;119u")
        viewer.wait_images(3, mark)
        viewer.send(b"\x1b[O")
        viewer.wait_quiet()
        viewer.send(b"\x1b[113;1;113u")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())

    # A double-click on the model moves the pivot there, which turns the view; on the background
    # the bar says nothing was hit.
    def test_double_click_pivot(self):
        viewer = self.start("--graphics", "blocks")
        viewer.wait_frame(image_frame)
        viewer.wait_quiet()
        mark = viewer.size()
        viewer.send(b"\x1b[<0;2;2M\x1b[<0;2;2m\x1b[<0;2;2M\x1b[<0;2;2m")
        viewer.wait_for(lambda out: b"No surface under the cursor" in out, mark)
        self.assertEqual([f for f in viewer.frames(mark) if image_frame(f)], [])
        mark = viewer.size()
        viewer.send(b"\x1b[<0;50;12M\x1b[<0;50;12m\x1b[<0;50;12M\x1b[<0;50;12m")
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # U turns the scene to +z up and frames it again.
    def test_up_axis_key(self):
        viewer = self.start("--graphics", "blocks")
        first = viewer.wait_frame(image_frame)
        time.sleep(0.3)
        mark = viewer.size()
        viewer.send(b"u")
        frame = viewer.wait_frame(image_frame, mark)
        self.assertNotEqual(frame, first)
        viewer.wait_for(lambda out: b"Up axis: +z" in out, mark)
        self.quit(viewer)

    def model_directory(self, names):
        """A fresh directory holding the moving triangle under each of `names`."""
        directory = Path(tempfile.mkdtemp(prefix="interactive-test-"))
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        for name in names:
            (directory / name).write_text(moving_triangle())
        return directory

    # A directory opens its first model by name; ] and [ load the others in the background and
    # retitle the window.
    def test_file_keys(self):
        directory = self.model_directory(["a.gltf", "notes.txt"])
        # Turned, so its frame differs from the first file's.
        turned = json.loads(moving_triangle())
        turned["nodes"][0]["rotation"] = [0, 0, 0.7071068, 0.7071068]
        (directory / "b.gltf").write_text(json.dumps(turned))
        viewer = self.start("--graphics", "blocks", "--animation", "none", model=directory)
        first = viewer.wait_frame(image_frame)
        viewer.wait_for(lambda out: b"\x1b]2;a.gltf" in out)
        mark = viewer.size()
        viewer.send(b"]")
        viewer.wait_for(lambda out: b"\x1b]2;b.gltf" in out, mark)
        self.assertNotEqual(viewer.wait_frame(image_frame, mark), first)
        mark = viewer.size()
        viewer.send(b"]")
        viewer.wait_for(lambda out: b"\x1b]2;a.gltf" in out, mark)
        self.quit(viewer)

    # A change on disk reloads the file and keeps the view; a file that no longer loads keeps the
    # old scene and says why. Ctrl+R reloads at once.
    def test_reload(self):
        directory = self.model_directory(["model.gltf"])
        model = directory / "model.gltf"
        viewer = self.start("--graphics", "blocks", "--animation", "none", model=model)
        viewer.wait_frame(image_frame)
        time.sleep(0.3)
        mark = viewer.size()
        viewer.send(b"\x1b[D")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        mark = viewer.size()
        viewer.send(b"\x12")
        viewer.wait_for(lambda out: b"Reloaded model.gltf" in out, mark)
        # Blocks redraw only changed cells, so the turned view drawn again writes no image.
        time.sleep(0.3)
        self.assertEqual([f for f in viewer.frames(mark) if image_frame(f)], [])
        time.sleep(0.3)
        mark = viewer.size()
        model.write_text("{")
        later = time.time() + 5
        os.utime(model, (later, later))
        viewer.wait_for(lambda out: b"model.gltf: " in out, mark)
        mark = viewer.size()
        model.write_text(moving_triangle())
        later += 5
        os.utime(model, (later, later))
        viewer.wait_for(lambda out: b"Reloaded model.gltf" in out, mark)
        self.quit(viewer)

    # The viewer may still be reading a FIFO when another load cancels it; opening one for writing
    # succeeds once it has a reader, and closing it ends the read.
    def end_fifo_read(self, fifo):
        deadline = time.monotonic() + TIMEOUT
        while True:
            try:
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
                return
            except OSError as error:
                if error.errno != errno.ENXIO or time.monotonic() > deadline:
                    raise
            time.sleep(0.01)

    # A reload that a step to another file cancels runs again when that file does not load.
    def test_cancelled_reload_runs_again(self):
        directory = self.model_directory(["a.gltf"])
        (directory / "b.gltf").write_text("{")
        model = directory / "a.gltf"
        viewer = self.start("--graphics", "blocks", "--animation", "none", model=directory)
        viewer.wait_frame(image_frame)
        os.mkfifo(directory / "fifo")
        later = time.time() + 5
        os.utime(directory / "fifo", (later, later))
        os.replace(directory / "fifo", model)
        viewer.wait_for(lambda out: b"Loading a.gltf" in out)
        mark = viewer.size()
        viewer.send(b"]")
        viewer.wait_for(lambda out: b"Loading b.gltf" in out, mark)
        self.end_fifo_read(model)
        viewer.wait_for(lambda out: b"b.gltf: " in out, mark)
        self.end_fifo_read(model)
        self.quit(viewer)

    # Quitting gives the terminal back at once but waits for a load to notice; a signal ends that
    # wait. A FIFO nobody writes to never lets the load notice.
    def test_signals_end_the_wait_for_a_load_after_quitting(self):
        directory = self.model_directory(["a.gltf", "b.gltf"])
        viewer = self.start("--graphics", "blocks", "--animation", "none", model=directory)
        viewer.wait_frame(image_frame)
        # The directory's list takes regular files only, so the FIFO comes after it.
        os.mkfifo(directory / "fifo")
        os.replace(directory / "fifo", directory / "b.gltf")
        mark = viewer.size()
        viewer.send(b"]")
        viewer.wait_for(lambda out: b"Loading b.gltf" in out, mark)
        viewer.send(b"q")
        viewer.wait_for(lambda out: ALT_LEAVE in out, mark)
        time.sleep(0.2)
        self.assert_restored(viewer)
        os.kill(viewer.pid, signal.SIGINT)
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGINT)}")

    # Ctrl+P renders the view at --screenshot-size and names the file in the bar. The directory is
    # longer than the bar, as macOS temporary directories are, and the name must still show.
    def test_screenshot(self):
        models = self.model_directory(["model.gltf"])
        directory = models / ("d" * 70)
        directory.mkdir()
        viewer = self.start("--graphics", "blocks", "--animation", "none", "--screenshot-size", "64x48",
                            "--screenshot-file", str(directory / "{model}_{n}.png"), model=models / "model.gltf")
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"\x10")
        viewer.wait_for(lambda out: b"Saved model_1.png" in out, mark)
        width, height, _, _ = read_png(directory / "model_1.png")
        self.assertEqual((width, height), (64, 48))
        mark = viewer.size()
        viewer.send(b"\x10")
        viewer.wait_for(lambda out: b"Saved model_2.png" in out, mark)
        self.quit(viewer)

    # Opening a FIFO nobody reads would freeze the viewer. The reason must show despite the long path.
    def test_screenshot_into_a_fifo_is_refused(self):
        models = self.model_directory(["model.gltf"])
        directory = models / ("d" * 70)
        directory.mkdir()
        fifo = directory / "shot.png"
        os.mkfifo(fifo)
        viewer = self.start("--graphics", "blocks", "--animation", "none", "--screenshot-size", "64x48",
                            "--screenshot-file", str(fifo), model=models / "model.gltf")
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.send(b"\x10")
        viewer.wait_for(lambda out: b"shot.png: not a regular file" in out, mark)
        self.quit(viewer)

    # Job control around the whole viewer: the cases below stop, continue and end it in the ways a
    # shell and a terminal can. TOSTOP in the pty stops a background job that writes or changes
    # the modes, so a stray write shows as a stop report instead of the expected end.

    # Ctrl+Z while the startup query waits for its reply: the viewer stops on the normal screen and
    # queries again after fg, since late replies would belong to neither query.
    def test_suspend_during_the_startup_query(self):
        viewer = self.start(reply=None)
        viewer.wait_for(lambda out: DSR in out)
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        # The query runs on the alternate screen and leaves it before the stop.
        before = viewer.drained(0)
        self.assertGreater(before.rfind(ALT_LEAVE), before.rfind(ALT_ENTER))
        self.assert_restored(viewer)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_for(lambda out: DSR in out, mark)
        viewer.send(PLAIN_REPLY)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # Ctrl+Z and fg under a real interactive shell, which takes the terminal back in between and
    # must find its own modes. Under the kitty keyboard flags Ctrl+Z is a key, and the flags come
    # off for the shell.
    def test_ctrl_z_and_fg_under_a_shell(self):
        for path in ("/bin/sh", shutil.which("bash")):
            for kitty_keys in (False, True):
                with self.subTest(shell=path, kitty_keys=kitty_keys):
                    if path is None:
                        self.skipTest("no bash on PATH")
                    self.ctrl_z_under_shell(path, kitty_keys)

    def ctrl_z_under_shell(self, path, kitty_keys):
        shell = Shell(path, KITTY_KEYS_REPLY if kitty_keys else PLAIN_REPLY)
        self.addCleanup(shell.close)
        shell.wait_for(lambda out: PROMPT in out)
        baseline = shell.shell_modes()
        mark = shell.size()
        job = shell.launch("--graphics", "blocks", "--no-input")
        shell.wait_frame(image_frame, mark)
        mark = shell.size()
        shell.send(b"\x1b[122;5u" if kitty_keys else b"\x1a")
        shell.wait_for(lambda out: PROMPT in out, mark)
        self.assertIn(leave_bytes(kitty_keys), shell.since(mark))
        self.assertEqual(shell.shell_modes(), baseline)
        mark = shell.size()
        shell.send(b"fg\n")
        shell.wait_frame(image_frame, mark)
        self.assertIn(enter_bytes(kitty_keys), shell.since(mark))
        mark = shell.size()
        shell.send(b"\x1b[113;1;113u" if kitty_keys else b"q")
        shell.wait_for(lambda out: PROMPT in out, mark)
        with self.assertRaises(ProcessLookupError):
            os.kill(job, 0)
        mark = shell.size()
        shell.send(b"printf 'JOB_RESULT=%s\\n' \"$?\"\n")
        shell.wait_for(lambda out: b"JOB_RESULT=0\r\n" in out, mark)
        shell.send(b"exit\n")
        self.assertEqual(shell.process.wait(timeout=TIMEOUT), 0)

    # Ctrl+Z again and again while frames stream and a drag is half sent: each stop restores the
    # terminal and each fg draws a whole frame.
    def test_suspend_repeats_during_spin_and_drag(self):
        viewer = self.start("--graphics", "blocks", "--spin", "--max-fps", "30")
        viewer.wait_frame(image_frame)
        for _ in range(3):
            mark = viewer.size()
            viewer.send(b"\x1b[<0;10;10M\x1b[<32;11;11M")
            viewer.wait_frame(image_frame, mark)
            viewer.send(b"\x1b[<32;")
            mark = viewer.size()
            os.killpg(viewer.pid, signal.SIGTSTP)
            self.assertEqual(viewer.next_report(), "stopped")
            viewer.wait_for(lambda out: LEAVE in out, mark)
            self.assert_restored(viewer)
            mark = viewer.size()
            viewer.command("fg")
            viewer.wait_for(lambda out: ENTER in out, mark)
            viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # A job continued in the background stays off the terminal, and stops again on SIGTSTP.
    def test_background_continuation_leaves_the_terminal_alone(self):
        viewer = self.start("--graphics", "blocks", "--spin", "--max-fps", "30", local_flags=termios.TOSTOP)
        viewer.wait_frame(image_frame)
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        viewer.wait_for(lambda out: LEAVE in out)
        mark = viewer.size()
        viewer.command("bg")
        # A slow machine shows less of the background run here, which errs toward passing.
        time.sleep(0.3)
        self.assertEqual(viewer.drained(mark), b"")
        self.assert_restored(viewer)
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        mark = viewer.size()
        self.assertEqual(viewer.drained(mark), b"")
        self.assert_restored(viewer)
        viewer.command("fg")
        viewer.wait_for(lambda out: ENTER in out, mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # Ctrl+Z while a frame waits for a terminal that stopped reading: the stop still comes, and
    # the cleanup ends the synchronized update the frame began.
    def test_suspend_closes_a_frame_cut_short(self):
        viewer = self.start("--graphics", "blocks", "--spin", "--max-fps", "30", cols=512, rows=256)
        viewer.wait_frame(image_frame)
        viewer.reading.clear()
        # The next frame fills the pty and blocks; a slow machine may stop between frames
        # instead, which errs toward passing.
        time.sleep(0.2)
        mark = viewer.size()
        for _ in range(8):
            os.killpg(viewer.pid, signal.SIGTSTP)
            time.sleep(0.001)
        viewer.reading.set()
        self.assertEqual(viewer.next_report(), "stopped")
        out = viewer.wait_for(lambda out: LEAVE in out, mark)
        self.assertNotIn(SYNC_BEGIN, out[out.index(LEAVE):])
        whole = viewer.since(0)
        before = whole[:whole.index(LEAVE)]
        self.assertGreater(before.rfind(SYNC_END), before.rfind(SYNC_BEGIN))
        self.assert_restored(viewer)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_for(lambda out: ENTER in out, mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # Ctrl+Z while another program holds the output stopped (tcflow): the stop still comes with
    # the modes restored, and the output stays stopped, since only that program may restart it.
    # The cleanup the terminal never got comes before the viewer enters again. FreeBSD queues it
    # while the output is stopped, so the probe's write can come between the two.
    def test_suspend_with_output_paused(self):
        viewer = self.start("--graphics", "blocks", input_flags=termios.IXON)
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.pause_output()
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        self.assert_restored(viewer)
        if FLUSH_KEEPS_OUTPUT_STOPPED:
            self.assertTrue(viewer.output_paused(mark))
        termios.tcflow(viewer.slave, termios.TCOON)
        viewer.command("fg")
        out = viewer.wait_for(lambda out: ENTER in out, mark)
        self.assertIn(LEAVE, out[:out.index(ENTER)])
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # SIGTERM while stopped, sent with SIGCONT in the background as a shell's kill does: the
    # viewer dies of it without taking the terminal back.
    def test_terminate_while_stopped(self):
        viewer = self.start("--graphics", "blocks", "--spin", "--max-fps", "30", local_flags=termios.TOSTOP)
        viewer.wait_frame(image_frame)
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        viewer.wait_for(lambda out: LEAVE in out)
        mark = viewer.size()
        viewer.command("term")
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGTERM)}")
        self.assert_restored(viewer)
        self.assertEqual(viewer.drained(mark), b"")

    # SIGINT for a stopped viewer acts once it continues, in the foreground or the background: it
    # ends the viewer, which does not take the terminal back first.
    def test_interrupt_while_stopped(self):
        for line in ("fg", "bg"):
            with self.subTest(continued=line):
                viewer = self.start("--graphics", "blocks", local_flags=termios.TOSTOP)
                viewer.wait_frame(image_frame)
                os.killpg(viewer.pid, signal.SIGTSTP)
                self.assertEqual(viewer.next_report(), "stopped")
                viewer.wait_for(lambda out: LEAVE in out)
                mark = viewer.size()
                os.killpg(viewer.pid, signal.SIGINT)
                viewer.command(line)
                self.assertEqual(viewer.finish(), f"signal {int(signal.SIGINT)}")
                self.assert_restored(viewer)
                self.assertEqual(viewer.drained(mark), b"")

    # The same after the output was stopped by another program during the suspend: the cleanup
    # could not reach the terminal then, so the dying viewer sends it once the output runs again.
    def test_terminate_while_stopped_after_a_stalled_cleanup(self):
        viewer = self.start("--graphics", "blocks", input_flags=termios.IXON, local_flags=termios.TOSTOP)
        viewer.wait_frame(image_frame)
        mark = viewer.size()
        viewer.pause_output()
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        self.assert_restored(viewer)
        if FLUSH_KEEPS_OUTPUT_STOPPED:
            self.assertTrue(viewer.output_paused(mark))
        termios.tcflow(viewer.slave, termios.TCOON)
        viewer.command("term")
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGTERM)}")
        self.assert_restored(viewer)
        out = viewer.wait_for(lambda out: LEAVE in out, mark)
        self.assertNotIn(ALT_ENTER, out)

    # SIGTERM for a viewer stopped in its startup query: it dies without ever entering the terminal,
    # and the handler sends the query's leave that the stopped output held back.
    def test_terminate_while_stopped_in_the_startup_query(self):
        viewer = self.start(reply=None, input_flags=termios.IXON, local_flags=termios.TOSTOP)
        viewer.wait_for(lambda out: DSR in out)
        mark = viewer.size()
        viewer.pause_output()
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        self.assert_restored(viewer)
        self.assertTrue(viewer.output_paused(mark))
        termios.tcflow(viewer.slave, termios.TCOON)
        viewer.command("term")
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGTERM)}")
        self.assert_restored(viewer)
        out = viewer.drained(0)
        self.assertNotIn(ALT_LEAVE, out[:mark])
        self.assertGreater(out.rfind(ALT_LEAVE), out.rfind(ALT_ENTER))

    # fg while another program holds the output stopped: the viewer waits to enter the terminal,
    # and SIGTERM still ends it with the modes restored.
    def test_terminate_during_a_paused_continuation(self):
        viewer = self.start("--graphics", "blocks", input_flags=termios.IXON)
        viewer.wait_frame(image_frame)
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")
        viewer.wait_for(lambda out: LEAVE in out)
        viewer.pause_output()
        viewer.command("fg")
        end = time.monotonic() + TIMEOUT
        while not viewer.raw():
            self.assertLess(time.monotonic(), end, "the viewer never took the terminal back")
            time.sleep(0.02)
        os.kill(viewer.pid, signal.SIGTERM)
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGTERM)}")
        self.assert_restored(viewer)
        termios.tcflow(viewer.slave, termios.TCOON)

    # Termination signals restore the terminal before the viewer dies of them, and the cleanup
    # is the last thing it writes. Q and SIGINT are test_session's and test_ctrl_c's.
    def test_termination_signals_restore_the_terminal(self):
        for number in (signal.SIGTERM, signal.SIGQUIT, signal.SIGHUP):
            with self.subTest(signal=number):
                viewer = self.start("--graphics", "blocks")
                viewer.wait_frame(image_frame)
                mark = viewer.size()
                os.kill(viewer.pid, number)
                self.assertEqual(viewer.finish(), f"signal {int(number)}")
                self.assert_restored(viewer)
                viewer.wait_for(lambda out: out.endswith(LEAVE), mark)

    # SIGTERM while a frame waits for a terminal that stopped reading: the cleanup still arrives
    # once the terminal reads again, after a stall longer than a suspend would wait.
    def test_termination_with_stalled_output(self):
        viewer = self.start("--graphics", "blocks", cols=512, rows=256, pause_at=ENTER)
        viewer.wait_for(lambda out: ENTER in out)
        # The first frame fills the pty and blocks; a slow machine may not reach it yet, which
        # errs toward passing.
        time.sleep(0.2)
        mark = viewer.size()
        os.kill(viewer.pid, signal.SIGTERM)
        time.sleep(0.2)
        viewer.reading.set()
        self.assertEqual(viewer.finish(), f"signal {int(signal.SIGTERM)}")
        self.assert_restored(viewer)
        viewer.wait_for(lambda out: out.endswith(LEAVE), mark)


def main():
    global RASTERMINAL
    parser = argparse.ArgumentParser()
    parser.add_argument("--rasterminal", required=True)
    args, rest = parser.parse_known_args()
    RASTERMINAL = Path(args.rasterminal).resolve()
    unittest.main(argv=[sys.argv[0], *rest])


if __name__ == "__main__":
    main()
