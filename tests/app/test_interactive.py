"""The interactive viewer through the real binary on a pseudo-terminal.

  test_interactive.py --rasterminal BIN [unittest arguments]

A fake terminal answers the startup query, so the presenter is the one the reply advertises. The
binary runs under a minimal job-control shell, as under a real one: a process group without a
parent in its session is orphaned, and the kernel drops Ctrl+Z's stop for those.
"""

import array
import base64
import errno
import fcntl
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
from pathlib import Path

import support
from support import FIXTURE, GPU_DEVICE, Gltf, moving_triangle, read_png

TIMEOUT = 60
# Of a pipeline, in milliseconds. Long next to a frame of a software renderer under a sanitizer.
COMPILE_DELAY = 3000

SYNC_BEGIN = b"\x1b[?2026h"
SYNC_END = b"\x1b[?2026l"
ALT_ENTER = b"\x1b[?1049h"
ALT_LEAVE = b"\x1b[?1049l"
CLEAR = b"\x1b[2J"
# What the picture is made of beside blanks. The bar has none of them.
BLOCK = re.compile(b"\xe2\x96[\x80-\x9f]")
DSR = b"\x1b[5n"
# What the viewer asks to time its frames, and before it leaves.
COLOR_QUERY = b"\x1b]4;255;?\x1b\\"
COLOR_REPLY = b"\x1b]4;255;rgb:eeee/eeee/eeee\x1b\\"
ANSWERS = {DSR: b"\x1b[0n", b"\x1b[c": b"\x1b[?62;22c", b"\x1b[>c": b"\x1b[>1;10;0c", b"\x1b[6n": b"\x1b[24;1R",
           COLOR_QUERY: COLOR_REPLY}
QUESTIONS = re.compile(b"|".join(re.escape(question) for question in ANSWERS))
CELL_SIZE_QUERY = b"\x1b[16t"
KITTY_KEYS_PUSH = b"\x1b[>31u\x1b[?u"
KITTY_KEYS_POP = b"\x1b[<u"

# Synchronized output on, so each frame arrives between SYNC_BEGIN and SYNC_END.
PLAIN_REPLY = b"\x1b[?2026;2$y\x1b[?62;22c\x1b[0n"
# Kitty graphics with PNG, proven by the refused broken one, and a 10x20-pixel cell, then the same.
KITTY_REPLY = b"\x1b_Gi=33;OK\x1b\\\x1b_Gi=34;EBADPNG:x\x1b\\\x1b[6;20;10t" + PLAIN_REPLY
# Kitty graphics that read the pictures from this computer's memory.
KITTY_MEMORY_REPLY = b"\x1b_Gi=%d;OK\x1b\\" % 32 + KITTY_REPLY
# Kitty graphics with SGR pixel mouse reports (mode 1016).
KITTY_PIXEL_MOUSE_REPLY = b"\x1b[?1016;2$y" + KITTY_REPLY
# Sixel in DA1 with xterm's geometry and register replies, and a 10x20-pixel cell.
SIXEL_REPLY = b"\x1b[6;20;10t\x1b[?2026;2$y\x1b[?62;4;22c\x1b[?2;0;1000;600S\x1b[?1;0;256S\x1b[0n"
# The kitty keyboard flags reply before DA1, so the viewer pushes its flags and keys arrive as CSI u.
KITTY_KEYS_REPLY = b"\x1b[?0u" + PLAIN_REPLY
# XTVERSION, which the viewer asks alone first when TMUX or STY is set but TERM names neither.
VERSION_QUERY = b"\x1b[>q"
TMUX_VERSION_REPLY = b"\x1bP>|tmux 3.4\x1b\\\x1b[0n\x1b[?1;2;4c"
OVER_SSH = {"SSH_CONNECTION": "10.0.0.2 50000 10.0.0.1 22"}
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


def ends_restored(out):
    """While a picture is on its way a last question follows, and the pty echoes an answer that comes
    after the viewer is gone."""
    return re.sub(b"(\x1b\\[>c)?(\\^\\[\\[[0-9;?>]*[cn])*$", b"", out).endswith(LEAVE)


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
    `reply`, or each query in turn with a list of replies (None leaves it to the test), then each
    question about its state as it comes, unless `answers` is off.
    `local_flags` are added to the pty's c_lflag and `input_flags` to its c_iflag. The reader stops
    reading once `pause_at` has arrived, as a terminal that stopped reading would. `link` gives the
    bytes per second and the round trip in seconds of a line whose buffers never fill, as over ssh:
    the output is there at once, and only the answers come when they would over that line."""

    def __init__(self, reply, cols, rows, cell, local_flags=0, input_flags=0, pause_at=None,
                 answers=True, link=None):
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
        self.answers = answers and bool(self.replies)
        self.answered = 0  # how far the output was searched for questions
        self.link = link
        self.line_free = 0.0  # when the line has carried everything so far
        self.on_the_way = []  # (time an answer arrives, answer)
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
            wait = 0.05
            if self.on_the_way:
                wait = min(wait, max(0.0, self.on_the_way[0][0] - time.monotonic()))
            ready, _, _ = select.select([self.master], [], [], wait)
            while self.on_the_way and self.on_the_way[0][0] <= time.monotonic():
                os.write(self.master, self.on_the_way.pop(0)[1])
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
                    self.answered = len(self.output)
                if self.answers and not self.replies:
                    for question in QUESTIONS.finditer(self.output, self.answered):
                        answers.append(ANSWERS[question[0]])
                        self.answered = question.end()
                if self.pause_at is not None and self.pause_at in self.output:
                    self.pause_at = None
                    self.reading.clear()
            if self.link:
                rate, round_trip = self.link
                self.line_free = max(self.line_free, time.monotonic()) + len(data) / rate
                self.on_the_way += [(self.line_free + round_trip, answer) for answer in answers]
                continue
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

    def wait_for(self, wanted, mark=0, timeout=TIMEOUT):
        """The output from `mark` once it contains the bytes `wanted`, or wanted(output) holds."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            out = self.since(mark)
            if wanted(out) if callable(wanted) else wanted in out:
                return out
            time.sleep(0.02)
        raise AssertionError(f"timed out; output from mark: {self.since(mark)[-600:]!r}")

    def wait_quiet(self):
        """Returns once nothing has arrived for longer than a slow computer waits before it draws the
        exact picture, which is a second at most. A viewer that keeps writing never gets there."""
        start = time.monotonic()
        while time.monotonic() < start + TIMEOUT:
            with self.lock:
                last = max(start, self.arrivals[-1][1] if self.arrivals else start)
            if time.monotonic() - last >= 1.3:
                return
            time.sleep(0.02)
        raise AssertionError("the output never paused")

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
        """Types `data`; returns the size of the output before it."""
        mark = self.size()
        os.write(self.master, data)
        return mark

    def modes(self):
        """The terminal modes now, through the master, which reports the slave's: macOS revokes
        the slave descriptors when the session leader exits. Without PENDIN, which BSD sets
        whenever ICANON turns on and clears at the next read."""
        modes = termios.tcgetattr(self.master)
        modes[3] &= ~termios.PENDIN
        return modes

    def typed_ahead(self):
        """How many bytes of input the next program would read."""
        # In canonical mode Linux counts complete lines only.
        mode = termios.tcgetattr(self.slave)
        raw = list(mode)
        raw[3] &= ~termios.ICANON
        termios.tcsetattr(self.slave, termios.TCSANOW, raw)
        waiting = struct.unpack("i", fcntl.ioctl(self.slave, termios.FIONREAD, struct.pack("i", 0)))[0]
        termios.tcsetattr(self.slave, termios.TCSANOW, mode)
        return waiting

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
        out = self.wait_for(marker, mark)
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
        for name in ("RASTERMINAL_CPU_ISA", "TMUX", "STY", "ZELLIJ", "SSH_CONNECTION", "SSH_CLIENT",
                     "SSH_TTY"):
            env.pop(name, None)
        env.update(extra)
        config_args = ["--no-config"] if config is None else ["--config", str(config)]
        command = [str(support.RASTERMINAL), *config_args, *map(str, args), str(model)]
        self.shell = subprocess.Popen([sys.executable, "-c", JOB_SHELL, str(report_w), str(command_r), *command],
                                      stdin=self.slave, stdout=self.slave, stderr=self.stderr, env=env,
                                      pass_fds=(report_w, command_r))
        os.close(report_w)
        os.close(command_r)
        self.pid = int(self.next_report().split()[1])
        self.ended = False

    def wait_for(self, wanted, mark=0, timeout=TIMEOUT):
        try:
            return super().wait_for(wanted, mark, timeout)
        except AssertionError as error:
            state = subprocess.run(["ps", "-o", "stat=,wchan=", "-p", str(self.pid)], check=False,
                                   capture_output=True, text=True)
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
        # bash saves what the test types into the user's history file otherwise.
        env = dict(os.environ, TERM="xterm-256color", COLORTERM="truecolor", PS1=PROMPT.decode(),
                   HISTFILE="/dev/null")
        for name in ("ENV", "RASTERMINAL_CPU_ISA", "TMUX", "STY"):
            env.pop(name, None)
        self.process = subprocess.Popen([sys.executable, "-c", SHELL_LEADER, path, str(self.pids[1])],
                                        stdin=self.slave, stdout=self.slave, stderr=self.slave, env=env,
                                        pass_fds=(self.pids[1],))
        os.close(self.pids[1])

    def shell_modes(self):
        """The pty's modes while the shell waits in `read`, where line editing leaves them alone."""
        mark = self.send(b"printf '%s%s\\n' RASTERMINAL_ TERMIOS_READY; read -r gate\n")
        self.wait_for(b"RASTERMINAL_TERMIOS_READY", mark)
        modes = self.modes()
        mark = self.send(b"\n")
        self.wait_for(PROMPT, mark)
        return modes

    def launch(self, *args):
        """Starts the viewer as a job that reports its pid on a pipe before exec; the pid."""
        quoted = " ".join("'" + str(a).replace("'", "'\\''") + "'" for a in
                          [support.RASTERMINAL, "--no-config", "--backend", "cpu", *args, FIXTURE])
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


def image_frame(frame):
    return BLOCK.search(frame) is not None


# A moving picture has the first id, a resting one the others.
SHOWN_IMAGE_DELETED = b"a=d,d=I,i=[1-3]"


def kitty_frame(frame):
    return b"\x1b_G" in frame and b"a=T" in frame


def kitty_uploads(out):
    """The id, width and file of each PNG picture in `out` that arrived whole, in order. Fails when
    anything but its next chunk follows a chunk that announced more, which a terminal would add to the
    picture."""
    pictures = []
    upload = None
    data = b""
    for keys, chunk in re.findall(b"\x1b_G([^;\x1b]*);?([^\x1b]*)\x1b\\\\", out):
        fields = dict(key.split(b"=", 1) for key in keys.split(b","))
        if upload is not None and not set(fields) <= {b"q", b"m"}:
            raise AssertionError(f"{keys!r} inside the upload of {upload!r}")
        if fields.get(b"a") == b"T":
            upload = fields
            data = b""
        if upload is None:
            continue
        data += chunk
        if fields.get(b"m", b"0") == b"0":
            png = base64.b64decode(data[:len(data) // 4 * 4])
            if png.endswith(b"IEND\xaeB`\x82"):
                pictures.append((int(upload[b"i"]), int(upload[b"s"]), png))
            upload = None
    return pictures


def kitty_pictures(out):
    return [(number, width) for number, width, _ in kitty_uploads(out)]


def triangle_soup(count, bin_name):
    """A glTF of `count` separate triangles in a row along +x, with its buffer in the file
    `bin_name` beside it; returns the glTF and the buffer's bytes."""
    points = array.array("f")
    for i in range(count):
        x = i * 0.001
        points.extend((x, 0, 0, x + 0.001, 0, 0, x, 0.001, 0))
    gltf = Gltf()
    positions = gltf.accessor("f", points, "VEC3", True)
    return gltf.text(bin_name, meshes=[{"primitives": [{"attributes": {"POSITION": positions}}]}]), gltf.data


class InteractiveTest(support.BinaryTest):
    def start(self, *args, backend=("cpu",), **kwargs):
        viewer = Viewer("--backend", *backend, *args, **kwargs)
        self.addCleanup(viewer.close)
        return viewer

    def start_blocks(self, *args, **kwargs):
        """The viewer drawing blocks, once its first image is there."""
        viewer = self.start("--graphics", "blocks", *args, **kwargs)
        viewer.wait_frame(image_frame)
        return viewer

    def assert_drawn_once(self, frames):
        """At most one moving frame, which has the HUD. Pictures at rest have none, and that of the view before
        can still arrive behind the key."""
        self.assertLessEqual(sum(b"? help" in f for f in frames), 1)

    def assert_restored(self, viewer):
        """The modes and the file status flags of the pty as they were before the viewer."""
        self.assertEqual(viewer.modes(), viewer.initial_modes)
        self.assertEqual(fcntl.fcntl(viewer.slave, fcntl.F_GETFL), viewer.initial_flags)

    def assert_killed(self, viewer, number):
        self.assertEqual(viewer.finish(), f"signal {int(number)}")

    def suspend(self, viewer):
        """Stops the job as Ctrl+Z does in a terminal without the kitty keyboard flags."""
        os.killpg(viewer.pid, signal.SIGTSTP)
        self.assertEqual(viewer.next_report(), "stopped")

    def resume(self, viewer):
        """Continues the stopped job in the foreground, which enters the terminal and draws again."""
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_for(ENTER, mark)
        viewer.wait_frame(image_frame, mark)

    def quit(self, viewer, key=b"q"):
        viewer.send(key)
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertEqual(viewer.modes(), viewer.initial_modes)
        # The job can end before the reader thread has drained the pty.
        viewer.wait_for(ALT_LEAVE)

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
        self.assertNotRegex(frame, BLOCK)
        # 80 columns and 23 rows of 10x20-pixel cells.
        self.assertIn(b"s=800,v=460", frame)
        mark = viewer.send(b"q")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertRegex(viewer.wait_for(ALT_LEAVE, mark), SHOWN_IMAGE_DELETED)

    # Ctrl+Z and a termination signal remove it too, before they leave the alternate screen: some
    # terminals would keep it over the shell.
    def test_kitty_image_goes_with_every_exit(self):
        def removed(viewer, mark):
            out = viewer.wait_for(ALT_LEAVE, mark)
            self.assertRegex(out[:out.index(ALT_LEAVE)], SHOWN_IMAGE_DELETED)

        viewer = self.start(reply=KITTY_REPLY)
        viewer.wait_frame(kitty_frame)
        mark = viewer.send(b"\x1a")
        self.assertEqual(viewer.next_report(), "stopped")
        removed(viewer, mark)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_frame(kitty_frame, mark)
        mark = viewer.size()
        os.kill(viewer.pid, signal.SIGTERM)
        self.assert_killed(viewer, signal.SIGTERM)
        removed(viewer, mark)

    def wait_exact(self, viewer, mark=0, exact=800):
        """The pictures that arrived whole after `mark`, once the exact one has."""
        viewer.wait_for(lambda out: any(width == exact for _, width in kitty_pictures(out)), mark)
        return kitty_pictures(viewer.since(mark))

    def start_over_link(self, rate, round_trip, *args, **kwargs):
        """The viewer sending kitty pictures over a line, once the exact one is there."""
        viewer = self.start(*args, reply=KITTY_REPLY, env=OVER_SSH, link=(rate, round_trip), **kwargs)
        self.wait_exact(viewer)
        return viewer

    # Too large a window fails the render after the screen was to be cleared.
    def test_an_error_after_a_resize_leaves_no_image(self):
        for reply in (KITTY_REPLY, KITTY_MEMORY_REPLY):
            with self.subTest(memory=reply == KITTY_MEMORY_REPLY):
                viewer = self.start(reply=reply)
                viewer.wait_frame(kitty_frame)
                viewer.wait_quiet()
                set_size(viewer.master, 80, 24, 800, 2000)
                os.killpg(viewer.pid, signal.SIGWINCH)
                self.assertEqual(viewer.finish(), "exit 1")
                self.assertIn("exceeds the backend's limit", viewer.error_text())
                last = dict(re.findall(b"q=2,(?:a=d,d=I,)?i=(\\d)(,p=1,a=T)?", viewer.since(0)))
                self.assertEqual(set(last.values()), {b""})

    def test_slow_link_gets_smaller_pictures_while_moving(self):
        viewer = self.start_over_link(60e3, 0.1)
        first = [width for _, width in kitty_pictures(viewer.since(0))]
        self.assertLess(first[0], 800)
        self.assertEqual(first[-1], 800)
        mark = viewer.size()
        for _ in range(5):
            start = viewer.send(TURN)
            viewer.wait_frame(kitty_frame, start)
        pictures = self.wait_exact(viewer, mark)
        self.assertGreater(len(pictures), 5)
        self.quit(viewer)

    # Over a link a drag is spread over the frames after it. None of it may get lost, and what follows
    # the drag acts on the view it led to.
    def test_a_smoothed_drag_ends_at_the_same_view(self):
        def view_after(viewer, *keys):
            mark = viewer.size()
            for key in keys:
                viewer.send(key)
                time.sleep(0.007)
            self.wait_exact(viewer, mark)
            viewer.wait_quiet()
            return pixels(viewer, mark)

        def pixels(viewer, mark):
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder, "picture.png")
                path.write_bytes(kitty_uploads(viewer.since(mark))[-1][2])
                return b"".join(read_png(path)[3])

        # Over the slower link the last picture has colors that are off by at most 1.
        def same(a, b):
            return len(a) == len(b) and all(abs(x - y) <= 1 for x, y in zip(a, b, strict=True))

        drag = [b"\x1b[<0;40;12M", *(b"\x1b[<32;%d;12M" % column for column in range(41, 56)), b"\x1b[<0;55;12m"]
        # One sample per pixel, so that no frame takes a second even in a sanitizer build.
        smoothed = self.start_over_link(1e6, 0.02, "--supersample", "1")
        viewer = self.start("--supersample", "1", reply=KITTY_REPLY)
        self.wait_exact(viewer)
        viewer.wait_quiet()
        start = pixels(viewer, 0)
        dragged = view_after(viewer, *drag)
        self.assertFalse(same(dragged, start))
        self.assertTrue(same(view_after(smoothed, *drag), dragged))
        self.assertTrue(same(view_after(smoothed, *drag[:-1], drag[-1] + b"r"), start))
        # The help screen takes no drags, and the one before it closes must not show up later.
        self.assertTrue(same(view_after(smoothed, b"?", *drag, b"\x1b"), start))
        self.quit(viewer)
        self.quit(smoothed)

    # A frame in shared memory waits until the terminal is through with the one before. A change of the
    # status line that came meanwhile goes right behind it, before the next answer.
    def test_the_status_line_behind_a_waiting_frame(self):
        viewer = self.start(reply=KITTY_MEMORY_REPLY, link=(1e9, 0.02))
        for _ in range(3):
            mark = viewer.send(TURN)
            viewer.wait_frame(kitty_frame, mark)
        viewer.wait_quiet()
        # The next frame is drawn for an answer as early as those before.
        viewer.link = (1e9, 0.6)
        mark = viewer.send(TURN)
        viewer.wait_frame(kitty_frame, mark)
        mark = viewer.send(TURN)
        time.sleep(0.1)
        viewer.send(b"v")
        viewer.wait_frame(kitty_frame, mark)
        sent = viewer.arrived(mark)
        viewer.wait_for(b"This file has no material variants", mark)
        said = next(time for end, time in viewer.arrivals if b"no material variants" in viewer.output[mark:end])
        self.assertGreaterEqual(said, sent)
        self.assertLess(said - sent, 0.2)
        self.quit(viewer)

    def test_a_screenshot_sends_no_picture(self):
        directory = self.temporary_directory()
        viewer = self.start("--screenshot-size", "64x48", "--screenshot-file", directory / "shot.png",
                            reply=KITTY_REPLY, env=OVER_SSH, link=(60e3, 0.05), cols=160)
        viewer.wait_for(b"s=1600,")
        viewer.wait_quiet()
        mark = viewer.send(b"\x10")
        viewer.wait_for(b"Saved shot.png", mark)
        viewer.wait_quiet()
        self.assertEqual(kitty_pictures(viewer.since(mark)), [])
        self.quit(viewer)

    def start_large_picture(self):
        """The viewer while its exact picture, 1600 pixels wide, goes over a slow line. About 29 KB may leave
        at once, before the speed is certain, and this is several times that."""
        viewer = self.start("--supersample", "1", reply=KITTY_REPLY, env=OVER_SSH, link=(30e3, 0.05), cols=160,
                            rows=60)
        viewer.wait_for(b"s=1600,")
        return viewer

    # The terminal is told that the upload is over before anything else.
    def test_a_key_ends_the_picture_on_its_way(self):
        viewer = self.start_large_picture()
        mark = viewer.send(TURN)
        viewer.wait_frame(kitty_frame, mark)
        pictures = kitty_pictures(viewer.since(0))
        self.assertTrue(all(width < 1600 for _, width in pictures))
        self.wait_exact(viewer, mark, 1600)
        self.quit(viewer)

    def test_leaving_ends_the_picture_on_its_way(self):
        for key, report in ((b"q", "exit 0"), (b"\x1a", "stopped")):
            with self.subTest(key=key):
                viewer = self.start_large_picture()
                mark = viewer.send(key)
                self.assertEqual(viewer.next_report(), report)
                viewer.ended = key == b"q"
                out = viewer.wait_for(ALT_LEAVE, mark)
                left = out.index(ALT_LEAVE)
                self.assertTrue(all(width < 1600 for _, width in kitty_pictures(viewer.since(0))))
                self.assertNotIn(b"\x1b_G", out[left:])
                # The last word on every image is its removal.
                last = dict(re.findall(b"q=2,(?:a=d,d=I,)?i=(\\d)(,p=1,a=T)?", viewer.since(0)))
                self.assertEqual(set(last.values()), {b""})

    # Without the kitty keyboard protocol nothing else waits for the terminal, and what came late would
    # be typed into the shell.
    def test_answers_on_a_long_line_do_not_reach_the_shell(self):
        viewer = self.start_over_link(1e6, 0.3)
        viewer.send(TURN * 3)
        mark = viewer.size()
        viewer.wait_frame(kitty_frame, mark)
        viewer.send(b"q")
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertEqual(viewer.on_the_way, [])
        self.assertEqual(viewer.typed_ahead(), 0)
        self.assert_restored(viewer)

    def test_frames_go_on_when_the_answers_stop(self):
        viewer = self.start_over_link(1e6, 0.02)
        viewer.answers = False
        for _ in range(8):
            mark = viewer.send(TURN)
            viewer.wait_frame(kitty_frame, mark)
        self.wait_exact(viewer, mark)
        self.quit(viewer)

    # VS Code hatches the cells of a deleted image until something clears them.
    def test_kitty_image_goes_before_a_clear(self):
        viewer = self.start(reply=KITTY_REPLY)
        viewer.wait_frame(kitty_frame)
        mark = viewer.send(b"?")
        frame = viewer.wait_frame(lambda f: b"? or Esc closes" in f, mark)
        self.assertRegex(frame[:frame.index(CLEAR)], SHOWN_IMAGE_DELETED)
        # The same clear again would delete an image that is gone.
        mark = viewer.send(b"?")
        self.assertNotIn(b"a=d", viewer.wait_frame(kitty_frame, mark))
        self.quit(viewer)

    # Without kitty in the reply, auto takes sixel.
    def test_sixel(self):
        viewer = self.start(reply=SIXEL_REPLY)
        frame = viewer.wait_frame(lambda f: b"\x1bP" in f and b"q" in f)
        self.assertNotRegex(frame, BLOCK)
        self.assertNotIn(b"\x1b_G", frame)
        self.quit(viewer)

    # tmux answers the query for itself, sixel included, whatever the terminal outside shows, and
    # takes a kitty APC as the pane title: inside it auto draws blocks and sends no kitty query.
    def test_multiplexer_takes_blocks(self):
        tmux = {"TMUX": "/tmp/tmux-1000/default,1,0"}
        cases = ((tmux, [TMUX_VERSION_REPLY, SIXEL_REPLY]),
                 ({"STY": "1.pts-0"}, [b"\x1b[0n\x1b[?1;2c", SIXEL_REPLY]),
                 ({**tmux, "TERM": "tmux-256color"}, SIXEL_REPLY))
        for env, reply in cases:
            with self.subTest(env=env):
                viewer = self.start(reply=reply, env=env)
                # tmux draws a marked update anew as a whole, so none is marked.
                viewer.wait_for(image_frame)
                self.assertNotIn(SYNC_BEGIN, viewer.since(0))
                self.assertNotIn(b"\x1b_G", viewer.since(0))
                self.assertNotIn(b"\x1bP", viewer.since(0))
                self.assertEqual(viewer.since(0).count(VERSION_QUERY), 1 if "TERM" in env else 2)
                self.quit(viewer)

    # tmux answers what the terminal behind it has not seen yet, unless a color was asked for first.
    def test_tmux_over_ssh(self):
        env = {"TERM": "tmux-256color", "TMUX": "/tmp/tmux-1000/default,1,0", **OVER_SSH}
        for start, asks in ((COLOR_REPLY, True), (b"", False)):
            with self.subTest(asks=asks):
                viewer = self.start(reply=b"\x1bP>|tmux 3.6\x1b\\" + start + PLAIN_REPLY, env=env)
                viewer.wait_for(image_frame)
                mark = viewer.size()
                for _ in range(3):
                    viewer.wait_for(image_frame, viewer.send(TURN))
                out = viewer.since(mark)
                self.assertEqual(DSR in out, asks)
                self.assertEqual(out.count(COLOR_QUERY + DSR), out.count(DSR))
                self.quit(viewer)
                self.assertEqual(viewer.typed_ahead(), 0)

    # A terminal window started from inside tmux inherits TMUX, but answers XTVERSION itself.
    def test_inherited_multiplexer_variable(self):
        viewer = self.start(
            reply=[b"\x1bP>|kitty(0.40.1)\x1b\\\x1b[0n\x1b[?62c", KITTY_REPLY], env={"TMUX": "/tmp/t,1,0"}
        )
        viewer.wait_frame(kitty_frame)
        self.quit(viewer)

    # zellij passes pictures on, but they run seconds behind over ssh.
    def test_zellij_takes_blocks_over_ssh(self):
        reply = b"\x1bP>|Zellij(4602)\x1b\\" + KITTY_REPLY
        here = {"ZELLIJ": "0"}
        for env, shown in ((here, kitty_frame), (OVER_SSH, kitty_frame), ({**here, **OVER_SSH}, image_frame)):
            with self.subTest(env=env):
                viewer = self.start(reply=reply, env=env)
                viewer.wait_frame(shown)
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
                viewer.wait_for(warning)
                self.quit(viewer)
        viewer = self.start("--graphics", "kitty", reply=KITTY_REPLY)
        viewer.wait_frame(kitty_frame)
        time.sleep(0.3)
        self.assertNotIn(b"--graphics", viewer.since(0))
        self.quit(viewer)

    def wait_gpu_frame(self, viewer, drawn=image_frame):
        """Waits for the viewer's first image; skips the test if it ended for want of a device."""
        start = time.monotonic()
        while not viewer.frames() and not viewer.reported() and time.monotonic() - start < TIMEOUT:
            time.sleep(0.05)
        if not viewer.frames():
            result = viewer.finish()
            reason = viewer.error_text()
            if result == "exit 1":
                self.skip_without_gpu(1, reason)
            self.fail(f"{result}: {reason}")
        viewer.wait_frame(drawn)

    # The GPU backend in the loop, on the device the environment selects (VK_DRIVER_FILES).
    def test_gpu(self):
        viewer = self.start_gpu()
        self.quit(viewer)
        self.assertNotIn("vulkan error: ", viewer.error_text())
        self.assertNotIn("vulkan warning: ", viewer.error_text())

    def start_gpu(self, *args, lose_after=None, lose_after_uploads=None, compile_delay=None, **kwargs):
        """The viewer on the GPU with the given RASTERMINAL_GPU_LOSE_AFTER and
        RASTERMINAL_GPU_COMPILE_DELAY hooks, once it has drawn its first frame; skips without a
        device."""
        env = {}
        if lose_after is not None:
            env["RASTERMINAL_GPU_LOSE_AFTER"] = str(lose_after)
        if lose_after_uploads is not None:
            env["RASTERMINAL_GPU_LOSE_AFTER_UPLOADS"] = str(lose_after_uploads)
        if compile_delay is not None:
            env["RASTERMINAL_GPU_COMPILE_DELAY"] = str(compile_delay)
        viewer = self.start("--graphics", "blocks", *args, backend=("gpu", "--gpu", GPU_DEVICE), cols=160, env=env,
                            **kwargs)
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
            mark = viewer.send(TURN)
            viewer.wait_frame(lambda f: True, mark)
        mark = viewer.since(0).index(lost)
        viewer.wait_for(b"Reloaded spot_wide.gltf", mark)
        viewer.wait_frame(image_frame, mark)
        mark = viewer.send(TURN)
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.3)
        self.assertNotIn(b"reloading on the CPU", viewer.since(0))
        self.assertNotIn(b"CPU backend", viewer.since(0))
        self.quit(viewer)

    # The second loss reloads into the CPU backend, which the bar names, and frames keep coming.
    def test_second_device_loss_goes_to_the_cpu(self):
        viewer = self.start_gpu("--spin", "--max-fps", "30", lose_after=1)
        viewer.wait_for(b"GPU device lost; reloading on a new device")
        viewer.wait_for(b"GPU device lost; reloading on the CPU")
        viewer.wait_for(b"CPU backend: the GPU device was lost twice")
        viewer.wait_images(5, viewer.size())
        self.quit(viewer)

    # A loss while another file loads leaves that load to install into the new backend, rather
    # than reloading the file on screen.
    def test_device_loss_during_a_load(self):
        directory = self.model_directory(["a.gltf"])
        (directory / "b.gltf").write_text(moving_triangle(rotation=[0, 0, 0.7071068, 0.7071068]))
        viewer = self.start_gpu("--animation", "none", lose_after=1, model=directory)
        mark = viewer.size()
        # One write: the file key starts the load and the turn renders, losing the device, in
        # the same pass.
        viewer.send(b"]" + TURN)
        viewer.wait_for(b"GPU device lost; reloading on a new device", mark)
        viewer.wait_for(b"\x1b]2;b.gltf", mark)
        viewer.wait_frame(image_frame, mark)
        time.sleep(0.3)
        self.assertNotIn(b"Reloaded", viewer.since(mark))
        self.assertNotIn(b"\x1b]2;a.gltf", viewer.since(mark))
        self.quit(viewer)

    # A loss while a broken file loads: that load installs nothing, so the file on screen loads
    # again into the new device once it fails.
    def test_device_loss_during_a_failing_load(self):
        directory = self.model_directory(["a.gltf"])
        (directory / "b.gltf").write_text("{")
        viewer = self.start_gpu("--animation", "none", lose_after=1, model=directory)
        mark = viewer.send(b"]" + TURN)
        viewer.wait_for(b"GPU device lost; reloading on a new device", mark)
        viewer.wait_for(b"Reloaded a.gltf", mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # Quitting while the new device is made and the file loads again restores the terminal first
    # and waits for both. The file grows on disk once the viewer shows it, so only the reload is
    # slow; it outlasts the quit even on an Apple M5, which the missing "Reloaded" shows.
    def test_quit_during_device_loss_recovery(self):
        directory = self.temporary_directory()

        def write_soup(count):
            gltf, data = triangle_soup(count, "soup.bin")
            (directory / "soup.gltf").write_text(gltf)
            (directory / "soup.bin").write_bytes(data)

        write_soup(100)
        # Without --no-watch the rewrite starts a reload of its own, which the loss would leave
        # to finish instead of reloading.
        viewer = self.start_gpu("--no-watch", lose_after=1, model=directory / "soup.gltf")
        write_soup(2_000_000)
        mark = viewer.send(TURN)
        viewer.wait_for(b"GPU device lost", mark)
        self.quit(viewer)
        self.assertNotIn(b"Reloaded", viewer.since(mark))

    # The drivers' own compile time varies and their caches hide it, so a second is added to each.
    # Without --no-watch the file checks would wake a loop that forgot to wait for the compile.
    def start_slow_compiles(self, *args, lose_after=None, **kwargs):
        viewer = self.start_gpu("--no-watch", *args, lose_after=lose_after, compile_delay=1000, **kwargs)
        if "--spin" not in args:
            viewer.wait_quiet()
        return viewer

    # At rest the image stays and the bar follows the key; the image comes without further input.
    def test_a_new_look_compiles_in_the_background(self):
        viewer = self.start_slow_compiles()
        mark = viewer.send(b"s")
        self.assertNotRegex(viewer.wait_frame(lambda f: True, mark), BLOCK)
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        self.assert_drawn_once(viewer.images(mark))
        self.quit(viewer)

    def test_frames_continue_while_a_look_compiles(self):
        viewer = self.start_slow_compiles("--spin", "--max-fps", "30")
        mark = viewer.send(b"s")
        time.sleep(0.8)
        self.assertGreaterEqual(len(viewer.images(mark)), 8)
        self.quit(viewer)

    # Off again before it was compiled: the image on screen is the one asked for.
    def test_a_look_taken_back_sends_no_image(self):
        viewer = self.start_slow_compiles()
        mark = viewer.send(b"s")
        viewer.wait_frame(lambda f: True, mark)
        viewer.send(b"s")
        time.sleep(1.5)
        self.assertEqual(viewer.images(mark), [])
        self.quit(viewer)

    # The exact picture waits for the look, and no longer once that is not wanted.
    def test_a_look_taken_back_at_rest_sharpens_the_picture(self):
        viewer = self.start("--no-watch", backend=("gpu", "--gpu", GPU_DEVICE), reply=KITTY_REPLY,
                            env=dict(OVER_SSH, RASTERMINAL_GPU_COMPILE_DELAY="1000"), link=(60e3, 0.05))
        self.wait_gpu_frame(viewer, kitty_frame)
        self.wait_exact(viewer)
        viewer.wait_quiet()
        mark = viewer.send(TURN)
        viewer.wait_frame(kitty_frame, mark)
        viewer.send(b"s")
        time.sleep(0.35)
        self.assertTrue(all(width < 800 for _, width in kitty_pictures(viewer.since(mark))))
        mark = viewer.send(b"s")
        self.wait_exact(viewer, mark)
        self.quit(viewer)

    # The bar hidden and shown again clears the screen, so the kept image goes out again.
    def test_a_cleared_screen_gets_its_image_while_a_look_compiles(self):
        viewer = self.start_slow_compiles()
        mark = viewer.send(b"hhs")
        self.assertTrue(image_frame(viewer.wait_frame(lambda f: True, mark)))
        viewer.wait_images(2, mark)
        self.quit(viewer)

    # A look that is ready while the help screen covers the image shows when it closes.
    def test_help_over_a_compiling_look(self):
        viewer = self.start_slow_compiles()
        mark = viewer.send(b"s")
        viewer.wait_frame(lambda f: True, mark)
        viewer.send(b"?")
        viewer.wait_frame(lambda f: b"Esc closes" in f, mark)
        time.sleep(1.5)
        self.assertEqual(viewer.images(mark), [])
        # Once the look is ready, which takes a while in a sanitizer build, nothing is left to poll for.
        if sys.platform.startswith("linux"):
            deadline = time.monotonic() + TIMEOUT
            switches = 10
            while switches >= 10:
                self.assertLess(time.monotonic(), deadline, f"{switches} wakeups in 1 s under help")
                switches = -voluntary_switches(viewer.pid)
                time.sleep(1.0)
                switches += voluntary_switches(viewer.pid)
        viewer.send(b"\x1b")
        viewer.wait_images(1, mark)
        self.quit(viewer)

    # The frame the turn renders loses the device while the look still compiles.
    def test_device_loss_while_a_look_compiles(self):
        viewer = self.start_slow_compiles(lose_after=1)
        mark = viewer.send(b"s")
        viewer.wait_frame(lambda f: True, mark)
        viewer.send(TURN)
        viewer.wait_for(b"GPU device lost; reloading on a new device", mark)
        viewer.wait_for(b"Reloaded spot_wide.gltf", mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # The first look goes unseen: one image, of both keys.
    def test_a_second_key_joins_a_compiling_look(self):
        viewer = self.start_slow_compiles()
        mark = viewer.send(b"s")
        viewer.wait_frame(lambda f: True, mark)
        viewer.send(b"g")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        self.assert_drawn_once(viewer.images(mark))
        self.quit(viewer)

    # A screenshot shows the look the keys ask for, which the screen does not show yet.
    def test_a_screenshot_while_a_look_compiles(self):
        directory = self.temporary_directory()
        viewer = self.start_slow_compiles("--screenshot-size", "64x48", "--screenshot-file", directory / "{n}.png")
        for keys, number in ((b"\x10", 1), (b"s\x10", 2), (b"\x10", 3)):
            mark = viewer.send(keys)
            viewer.wait_for(b"Saved %d.png" % number, mark)
        before, during, after = (read_png(directory / f"{n}.png") for n in (1, 2, 3))
        self.assertNotEqual(before, during)
        self.assertEqual(during, after)
        self.quit(viewer)

    def test_a_file_switch_while_a_look_compiles(self):
        models = self.model_directory(["a.gltf"])
        (models / "b.gltf").write_text(moving_triangle(rotation=[0, 0, 0.7071068, 0.7071068]))
        viewer = self.start_slow_compiles(model=models)
        mark = viewer.send(b"s")
        viewer.wait_frame(lambda f: True, mark)
        viewer.send(b"]")
        viewer.wait_for(b"b.gltf", mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # One row holds only the bar, so the image is gone when its space comes back.
    def test_no_room_for_the_image_while_a_look_compiles(self):
        viewer = self.start_slow_compiles()
        mark = viewer.send(b"s")
        viewer.wait_frame(lambda f: True, mark)
        set_size(viewer.slave, 80, 1)
        viewer.wait_for(b"\x1b[1;1H", mark)
        mark = viewer.size()
        set_size(viewer.slave, 80, 24)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    def test_quitting_while_a_look_compiles(self):
        viewer = self.start_slow_compiles()
        mark = viewer.send(b"s")
        viewer.wait_frame(lambda f: True, mark)
        self.quit(viewer)

    # A moving triangle that turns to glass halfway through its animation of a second.
    def turning_to_glass(self):
        gltf = Gltf()
        positions = gltf.accessor("f", (-0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0), "VEC3", True)
        times = gltf.accessor("f", (0, 0.5, 1), "SCALAR", True)
        places = gltf.accessor("f", (-0.5, 0, 0, 0, 0, 0, 0.5, 0, 0), "VEC3")
        factors = gltf.accessor("f", (0, 0, 1), "SCALAR")
        pointer = "/materials/0/extensions/KHR_materials_transmission/transmissionFactor"
        target = {"path": "pointer", "extensions": {"KHR_animation_pointer": {"pointer": pointer}}}
        path = self.temporary_directory() / "glass.gltf"
        path.write_text(gltf.text(
            extensionsUsed=["KHR_animation_pointer", "KHR_materials_transmission"],
            materials=[{"extensions": {"KHR_materials_transmission": {}}}],
            meshes=[{"primitives": [{"attributes": {"POSITION": positions}, "material": 0}]}],
            animations=[{"channels": [{"sampler": 0, "target": {"node": 0, "path": "translation"}},
                                      {"sampler": 1, "target": target}],
                         "samplers": [{"input": times, "output": places}, {"input": times, "output": factors}]}]))
        return path

    def longest_pause(self, viewer, seconds):
        """The longest time without a new image in the next `seconds`."""
        start = last = time.monotonic()
        mark = viewer.size()
        longest = 0.0
        while time.monotonic() < start + seconds:
            if viewer.images(mark):
                mark = viewer.size()
                last = time.monotonic()
            longest = max(longest, time.monotonic() - last)
            time.sleep(0.02)
        return longest

    # The first image shows at once and the camera turns, but the clock stands until the glass is compiled. Then
    # it starts by itself, from where it stood.
    def test_an_animation_waits_for_its_pipelines(self):
        viewer = self.start_gpu("--no-watch", "--play", "--max-fps", "30", model=self.turning_to_glass(),
                                compile_delay=COMPILE_DELAY)
        mark = viewer.send(TURN)
        viewer.wait_images(1, mark)
        time.sleep(0.3)
        self.assert_drawn_once(viewer.images(mark))
        self.assertNotIn(b"0.1/1.0s", viewer.since(0))
        viewer.wait_for(b"0.1/1.0s", mark)
        viewer.wait_images(8, mark)
        self.quit(viewer)

    # The old look plays on until the new one and its glass are there, and the clock never stops. A slow
    # device misses the high frame rate and draws the moving frames with fewer samples.
    def test_an_animation_goes_on_while_a_look_compiles(self):
        model = self.turning_to_glass()
        # lavapipe leaves part of the compiling to the first draw, which would count as a pause here. Its cache on
        # disk takes that away.
        for shadows in ("--no-shadows", "--shadows"):
            viewer = self.start_gpu("--no-watch", "--play", shadows, model=model)
            viewer.wait_for(b"0.9/1.0s")
            self.quit(viewer)
        for rate in (("--max-fps", "30"), ("--target-fps", "200")):
            with self.subTest(rate=rate):
                viewer = self.start_gpu("--no-watch", "--play", *rate, model=model, compile_delay=COMPILE_DELAY)
                viewer.wait_for(b"0.1/1.0s")
                viewer.send(b"s")
                self.assertLess(self.longest_pause(viewer, 2.0 * COMPILE_DELAY / 1000), 0.6 * COMPILE_DELAY / 1000)
                self.quit(viewer)

    # The frame the turn renders loses the device while the clock stands.
    def test_device_loss_while_an_animation_waits(self):
        viewer = self.start_gpu("--no-watch", "--play", "--max-fps", "30", model=self.turning_to_glass(),
                                compile_delay=1000, lose_after=1)
        viewer.send(TURN)
        # On a busy machine the animation starts before the turn, and its frame loses the device.
        lost = b"GPU device lost; reloading on a new device"
        mark = viewer.wait_for(lost).index(lost)
        viewer.wait_images(1, mark)
        self.quit(viewer)

    def test_an_animation_without_new_pipelines_never_waits(self):
        path = self.temporary_directory() / "moving.gltf"
        path.write_text(moving_triangle())
        viewer = self.start_gpu("--no-watch", "--play", "--max-fps", "30", model=path,
                                compile_delay=COMPILE_DELAY)
        self.assertLess(self.longest_pause(viewer, COMPILE_DELAY / 1000), 0.6 * COMPILE_DELAY / 1000)
        self.quit(viewer)

    # The variant's material blends, which needs pipelines of its own.
    def test_a_new_variant_compiles_in_the_background(self):
        gltf = Gltf()
        positions = gltf.accessor("f", (-0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0), "VEC3", True)
        variants = {"variants": [{"name": "glass"}]}
        mappings = {"mappings": [{"material": 1, "variants": [0]}]}
        path = self.temporary_directory() / "variants.gltf"
        path.write_text(gltf.text(
            extensionsUsed=["KHR_materials_variants"], extensions={"KHR_materials_variants": variants},
            materials=[{}, {"alphaMode": "BLEND", "pbrMetallicRoughness": {"baseColorFactor": [1, 0, 0, 0.5]}}],
            meshes=[{"primitives": [{"attributes": {"POSITION": positions}, "material": 0,
                                     "extensions": {"KHR_materials_variants": mappings}}]}]))
        viewer = self.start_slow_compiles(model=path)
        mark = viewer.send(b"v")
        self.assertNotRegex(viewer.wait_frame(lambda f: True, mark), BLOCK)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # The MiB of GPU memory `model` needs with its textures at their smallest, from the error a budget
    # of 1 byte gives; each of its parts rounds up.
    def scene_need(self, model):
        proc = self.run_binary("--output", model.with_suffix(".png"), "--backend", "gpu", "--gpu", GPU_DEVICE,
                               "--size", "16x8", model, env={"RASTERMINAL_GPU_MEMORY_BUDGET": "1"})
        self.skip_without_gpu(proc.returncode, proc.stderr)
        need = re.search(r"the scene needs (\d+) MiB", proc.stderr)
        self.assertIsNotNone(need, proc.stderr)
        return int(need.group(1))

    # Under --backend auto, a file the GPU cannot hold goes to a CPU backend that the bar names. The
    # budget is a's need rounded up, which b's extra geometry exceeds by more than the rounding of
    # the four parts.
    def test_upload_falls_back_to_the_cpu(self):
        directory = self.model_directory(["a.gltf"])
        gltf, data = triangle_soup(400_000, "b.bin")
        (directory / "b.gltf").write_text(gltf)
        (directory / "b.bin").write_bytes(data)
        budget = self.scene_need(directory / "a.gltf")
        self.assertGreater(self.scene_need(directory / "b.gltf"), budget + 4)
        env = {"RASTERMINAL_GPU_MEMORY_BUDGET": str(budget << 20)}
        viewer = self.start_blocks("--animation", "none", backend=("auto", "--gpu", GPU_DEVICE), cols=160, env=env,
                                   model=directory)
        self.assertNotIn(b"CPU backend", viewer.since(0))
        mark = viewer.send(b"]")
        viewer.wait_for(b"\x1b]2;b.gltf", mark)
        viewer.wait_for(b"CPU backend: the scene needs", mark)
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # A device lost during the startup upload goes on to a new device, and the bar says so. At 0
    # the hook loses every backend's first upload, so the second device is lost too and the CPU
    # draws.
    def test_device_loss_during_the_startup_upload(self):
        viewer = self.start_gpu(lose_after_uploads=0)
        viewer.wait_for(b"GPU device lost; continuing on a new device")
        viewer.wait_for(b"GPU device lost; continuing on the CPU")
        self.quit(viewer)

    # A device lost during an install's upload: the install goes on to the next backend rather
    # than loading the file again, and the bar shows the loss before "Reloaded". Each backend
    # completes one upload, so the reload's upload loses the first device and the new one takes
    # the scene.
    def test_device_loss_during_a_reload_upload(self):
        viewer = self.start_gpu(lose_after_uploads=1)
        mark = viewer.send(b"\x12")
        viewer.wait_for(b"GPU device lost; continuing on a new device", mark)
        lost = viewer.since(mark).index(b"GPU device lost; continuing on a new device")
        viewer.wait_for(b"Reloaded spot_wide.gltf", mark + lost)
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
        # The color type of the PNG: 2 is RGB, 6 RGBA.
        for args, color_type in (((), 2), (("--transparent-background",), 6)):
            frame = image("--graphics", "kitty", *args, reply=KITTY_REPLY)
            start = frame.index(b";", frame.index(b"f=100")) + 1
            self.assertEqual(base64.b64decode(frame[start:start + 64])[25], color_type)

    def test_explicit_kitty_needs_the_cell_size(self):
        viewer = self.start("--graphics", "kitty", cell=(0, 0))
        self.assertEqual(viewer.finish(), "exit 1")
        self.assertIn("--graphics kitty: the terminal does not report its cell size in pixels", viewer.error_text())
        self.assertEqual(viewer.modes(), viewer.initial_modes)

    # On-demand rendering: once drawn, an idle viewer neither renders nor writes, and its loop
    # blocks until something happens instead of waking to look.
    def test_idle(self):
        viewer = self.start_blocks()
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
        viewer = self.start_blocks(cols=40, rows=12)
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
        viewer = self.start_blocks()
        mark = viewer.size()
        set_size(viewer.slave, 100, 30)
        # The image fills the 29 rows above the HUD and the bar moves to the new last row. The exact picture
        # of the old size can still come first.
        frame = viewer.wait_frame(lambda f: image_frame(f) and b"\x1b[30;1H" in f, mark)
        self.assertIn(b"\x1b[29;1H", frame)
        self.assertIn(b"? help", frame)
        # Blocks draw no pixels, so nothing asks for the cell size.
        self.assertNotIn(CELL_SIZE_QUERY, viewer.since(mark))
        self.quit(viewer)

    def resize_and_answer(self, viewer, cols, rows, window_cell, answer):
        """Resizes the pty and answers the cell-size request that follows with `answer`
        (width, height), or leaves it unanswered for None. Returns the mark before the resize."""
        mark = viewer.size()
        set_size(viewer.slave, cols, rows, *window_cell)
        viewer.wait_for(CELL_SIZE_QUERY, mark)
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
        viewer.wait_for(geometry_query, mark)
        viewer.send(b"\x1b[?2;0;1000;600S")
        # 29 rows of 20 pixels above the HUD, cut to whole bands.
        viewer.wait_frame(lambda f: b'"1;1;1000;576' in f, mark)
        self.quit(viewer)

    # tmux reports sixel for itself while the viewer draws blocks there, so a resize leaves the
    # sixel limit alone.
    def test_sixel_limit_only_for_sixel(self):
        viewer = self.start_blocks(reply=SIXEL_REPLY.replace(b"1000;600S", b"400;200S"))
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
        mark = viewer.send(b"h")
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
        viewer.wait_for(b"--supersample 4 reduced to 3", mark)
        self.quit(viewer)

    def test_suspend_and_resume(self):
        viewer = self.start_blocks()
        viewer.send(b"\x1a")
        self.assertEqual(viewer.next_report(), "stopped")
        viewer.wait_for(LEAVE)
        self.assert_restored(viewer)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_for(ENTER, mark)
        self.assertTrue(viewer.raw())
        # The terminal lost the image, so the whole image comes again, not only changed cells.
        frame = viewer.wait_frame(image_frame, mark)
        self.assertIn(b"\x1b[1;1H", frame)
        self.assertIn(b"\x1b[23;1H", frame)
        self.quit(viewer)

    def last_question(self, viewer, mark):
        """The one the viewer asks behind the bytes that leave the terminal."""
        out = viewer.wait_for(lambda out: QUESTIONS.search(out.partition(ALT_LEAVE)[2]), mark)
        return QUESTIONS.search(out.partition(ALT_LEAVE)[2])[0]

    # The terminal reports the release of the key that quits before it has read that the viewer is
    # gone. The viewer waits for the terminal's answer and drops everything before it.
    def test_late_key_release_does_not_reach_the_shell(self):
        viewer = self.start_blocks(reply=KITTY_KEYS_REPLY)
        viewer.answers = False
        mark = viewer.send(b"\x1b[113;1:1u")
        question = self.last_question(viewer, mark)
        self.assertTrue(viewer.raw())
        viewer.send(b"\x1b[113;1:3u")
        time.sleep(0.05)
        viewer.send(ANSWERS[question])
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertEqual(viewer.typed_ahead(), 0)
        self.assert_restored(viewer)

    # The answers to the questions around a frame come after the viewer has quit. It waits for the one
    # to a question of another kind, which comes after all of them.
    def test_late_answers_do_not_reach_the_shell(self):
        viewer = self.start_blocks()
        viewer.answers = False
        turned = viewer.send(TURN)
        viewer.wait_for(DSR, turned)
        viewer.wait_frame(image_frame, turned)
        mark = viewer.send(b"q")
        question = self.last_question(viewer, mark)
        self.assertNotEqual(question, DSR)
        self.assertTrue(viewer.raw())
        viewer.send(ANSWERS[DSR] * viewer.since(turned).count(DSR))
        time.sleep(0.05)
        self.assertTrue(viewer.raw())
        viewer.send(ANSWERS[question])
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertEqual(viewer.typed_ahead(), 0)
        self.assert_restored(viewer)

    # The Windows 10 console knows only DA1 and the cursor position.
    def test_late_answers_of_a_terminal_that_knows_only_da1(self):
        viewer = self.start(reply=KITTY_REPLY.replace(ANSWERS[DSR], b""), env=OVER_SSH, link=(1e6, 0.02))
        self.wait_exact(viewer)
        viewer.wait_quiet()
        viewer.answers = False
        turned = viewer.send(TURN)
        # One before the picture and one behind it.
        viewer.wait_for(lambda out: out.count(b"\x1b[c") >= 2, turned)
        asked = viewer.since(turned)
        self.assertNotIn(DSR, asked)
        self.assertNotIn(b"\x1b[>c", asked)
        mark = viewer.send(b"q")
        question = self.last_question(viewer, mark)
        self.assertEqual(question, b"\x1b[6n")
        viewer.send(ANSWERS[b"\x1b[c"] * asked.count(b"\x1b[c"))
        time.sleep(0.05)
        self.assertTrue(viewer.raw())
        viewer.send(ANSWERS[question])
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertEqual(viewer.typed_ahead(), 0)
        self.assert_restored(viewer)

    # What came right behind the key was read already, so the viewer must not wait for it.
    def test_answers_behind_the_key_that_quits(self):
        viewer = self.start(reply=KITTY_REPLY.replace(ANSWERS[DSR], b""), env=OVER_SSH, link=(1e6, 0.02))
        self.wait_exact(viewer)
        viewer.wait_quiet()
        viewer.answers = False
        turned = viewer.send(TURN)
        # One before the picture and one behind it.
        viewer.wait_for(lambda out: out.count(b"\x1b[c") >= 2, turned)
        # From here on the terminal answers what the viewer asks, which may be nothing.
        with viewer.lock:
            viewer.answered = len(viewer.output)
            viewer.answers = True
        asked = viewer.since(turned)[:viewer.answered - turned]
        start = time.monotonic()
        viewer.send(b"q" + ANSWERS[b"\x1b[c"] * asked.count(b"\x1b[c"))
        self.assertEqual(viewer.finish(), "exit 0", viewer.error_text())
        self.assertLess(time.monotonic() - start, 1.5)  # 2 s without the answer
        self.assertEqual(viewer.typed_ahead(), 0)

    # The undo bytes pop one entry of the terminal's keyboard and title stacks; popping again would take
    # what another program pushed.
    def test_signal_while_waiting_for_late_releases_restores_once(self):
        viewer = self.start_blocks(reply=KITTY_KEYS_REPLY)
        viewer.answers = False
        mark = viewer.send(b"q")
        self.last_question(viewer, mark)
        os.killpg(viewer.pid, signal.SIGTERM)
        viewer.finish()
        self.assertEqual(viewer.since(mark).count(ALT_LEAVE), 1)
        self.assertFalse(viewer.raw())

    def test_hide_hud(self):
        viewer = self.start_blocks()
        mark = viewer.send(b"h")
        frame = viewer.wait_frame(image_frame, mark)
        # The image takes the HUD's row.
        self.assertIn(b"\x1b[24;1H", frame)
        self.assertNotIn(b"? help", frame)
        self.quit(viewer)

    # Messages and their expiry redraw the bar alone: no image bytes.
    def test_hud_only_redraw(self):
        viewer = self.start_blocks()
        viewer.wait_quiet()  # the exact picture follows the first one
        mark = viewer.send(b"v")
        shown = viewer.wait_frame(lambda f: b"This file has no material variants" in f, mark)
        self.assertNotRegex(shown, BLOCK)
        self.assertEqual(shown.count(b"\x1b[24;1H"), 1)
        self.assertLess(len(shown), 400)
        cleared = viewer.wait_frame(lambda f: b"material variants" not in f, mark + viewer.since(mark).find(shown)
                                    + len(shown), timeout=10)
        self.assertNotRegex(cleared, BLOCK)
        self.assertIn(b"? help", cleared)
        self.quit(viewer)

    def test_help_screen(self):
        viewer = self.start_blocks()
        mark = viewer.send(b"?")
        help_screen = viewer.wait_frame(lambda f: b"? or Esc closes" in f, mark)
        self.assertIn(b"Orbit left", help_screen)
        total = int(re.search(rb"1-23 of (\d+)", help_screen).group(1))
        # Down, Page Down, the wheel and End scroll; Up at the top does nothing.
        for key, first in ((b"\x1b[B", 2), (b"\x1b[6~", 25), (b"\x1b[<65;10;10M", 28),
                           (b"\x1b[F", total - 22)):
            mark = viewer.send(key)
            viewer.wait_frame(lambda f, first=first: f"{first}-{first + 22} of {total}".encode() in f, mark)
        mark = viewer.send(b"\x1b[H\x1b[A")
        viewer.wait_frame(lambda f: b"1-23 of" in f, mark)
        time.sleep(0.3)
        self.assertEqual([f for f in viewer.frames(mark) if b"1-23 of" not in f], [])
        mark = viewer.send(b"\x1b")
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # A key.<action> line in the config file replaces the action's default key, on the help screen
    # too.
    def test_rebinding(self):
        directory = self.temporary_directory()
        config = directory / "config"
        config.write_text("key.toggle-hud = z\nkey.help = f1\n")
        viewer = self.start_blocks(config=config)
        viewer.wait_quiet()
        mark = viewer.send(b"h")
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
        directory = self.temporary_directory()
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
        viewer.wait_quiet()
        mark = viewer.send(b"h")
        time.sleep(0.5)
        self.assertEqual(viewer.since(mark), b"")
        self.quit(viewer)

    # Ctrl+C is SIGINT without the kitty keyboard flags; the viewer restores the terminal and
    # dies of the signal, as the shell expects.
    def test_ctrl_c(self):
        viewer = self.start_blocks()
        viewer.send(b"\x03")
        self.assert_killed(viewer, signal.SIGINT)
        viewer.wait_for(ALT_LEAVE)
        self.assertEqual(viewer.modes(), viewer.initial_modes)

    # Under the kitty keyboard flags Ctrl+Z and Ctrl+C arrive as keys instead of signals; both
    # work with and without the flags and --no-input. The flags come off for the shell while the
    # viewer is stopped and go back on when it resumes. The cases hold every pair of settings, and
    # the one where Ctrl+C must get through as a key that --no-input would drop.
    def test_suspend_everywhere(self):
        for kitty_keys, no_input, ctrl_c in ((False, False, True), (False, True, False), (True, False, False),
                                             (True, True, True)):
            with self.subTest(kitty_keys=kitty_keys, no_input=no_input, ctrl_c=ctrl_c):
                self.suspend_and_end(kitty_keys, no_input, ctrl_c)

    def suspend_and_end(self, kitty_keys, no_input, ctrl_c):
        flags = ["--no-input"] if no_input else []
        viewer = self.start_blocks(*flags, reply=KITTY_KEYS_REPLY if kitty_keys else PLAIN_REPLY)
        self.assertEqual(KITTY_KEYS_PUSH in viewer.since(0), kitty_keys)
        mark = viewer.send(b"\x1b[122;5u" if kitty_keys else b"\x1a")
        self.assertEqual(viewer.next_report(), "stopped")
        left = viewer.wait_for(ALT_LEAVE, mark)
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
            self.assert_killed(viewer, signal.SIGINT)
        viewer.wait_for(ALT_LEAVE, mark)
        self.assertEqual(viewer.modes(), viewer.initial_modes)

    # Both presses arrive before a frame, so the camera on screen never changes. The spin still
    # needs its pose to continue from.
    def test_spin_after_a_camera_round_trip(self):
        gltf = Gltf()
        positions = gltf.accessor("f", (-0.5, -0.5, 0, 0.5, -0.5, 0, 0, 0.5, 0), "VEC3", True)
        path = self.temporary_directory() / "camera.gltf"
        path.write_text(gltf.text(
            scenes=[{"nodes": [0, 1]}], nodes=[{"mesh": 0}, {"camera": 0, "translation": [0, 0, 3]}],
            cameras=[{"type": "perspective", "perspective": {"yfov": 0.8, "znear": 0.1}}],
            meshes=[{"primitives": [{"attributes": {"POSITION": positions}}]}]))
        viewer = self.start_blocks("--camera", "0", model=path)
        viewer.wait_quiet()
        viewer.send(b"cc")
        viewer.wait_quiet()
        mark = viewer.send(b"o")
        viewer.wait_images(3, mark)
        self.quit(viewer)

    # A camera key renders a new image, then the viewer is idle again.
    def test_arrow_renders_once(self):
        viewer = self.start_blocks()
        viewer.wait_quiet()
        mark = viewer.send(b"\x1b[C")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        self.assert_drawn_once(viewer.frames(mark))
        self.quit(viewer)

    def test_mouse(self):
        viewer = self.start_blocks()
        time.sleep(0.3)
        mark = viewer.size()
        # SGR left press, two drag steps and the release.
        viewer.send(b"\x1b[<0;40;12M\x1b[<32;44;12M")
        viewer.wait_frame(image_frame, mark)
        mark = viewer.send(b"\x1b[<32;48;14M\x1b[<0;48;14m")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        mark = viewer.size()
        # One wheel step, one frame.
        viewer.send(b"\x1b[<64;40;12M")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        self.assert_drawn_once(viewer.frames(mark))
        self.quit(viewer)

    def drag_image(self, reply, press, drag):
        """The first picture, the last one after a left drag from `press` to `drag` (x, y in report
        units), and whether the viewer turned on pixel reports."""
        viewer = self.start("--graphics", "kitty", reply=reply)
        viewer.wait_frame(kitty_frame)
        time.sleep(0.3)
        mark = viewer.send(b"\x1b[<0;%d;%dM\x1b[<32;%d;%dM\x1b[<0;%d;%dm" % (*press, *drag, *drag))
        # Moving pictures, all with id 1, are not exact. The resting one is.
        viewer.wait_for(lambda out: any(number != 1 for number, *_ in kitty_uploads(out)), mark)
        viewer.wait_quiet()
        (_, *first), (_, *last) = kitty_uploads(viewer.since(0))[0], kitty_uploads(viewer.since(mark))[-1]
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
        viewer = self.start_blocks("--spin", "--max-fps", "30")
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
    # draws frames by itself; Space pauses it and `.` steps one frame. --play starts it at launch.
    def test_playback(self):
        model = self.model_directory(["moving.gltf"]) / "moving.gltf"
        viewer = self.start_blocks("--max-fps", "30", model=model)
        viewer.wait_for(b"1 animation, Space plays")
        viewer.wait_quiet()
        mark = viewer.send(b" ")
        viewer.wait_images(3, mark)
        viewer.send(b" ")
        viewer.wait_quiet()
        mark = viewer.send(b".")
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)
        viewer = self.start_blocks("--max-fps", "30", "--play", model=model)
        viewer.wait_images(3, viewer.size())
        self.quit(viewer)

    def walk(self, flags=b"31", tab=b"\x1b[9u\x1b[9;1:3u"):
        """A viewer in first person whose terminal reports the keyboard flags `flags` and sends `tab`
        for the Tab key."""
        viewer = self.start_blocks("--max-fps", "30", reply=KITTY_KEYS_REPLY)
        viewer.send(b"\x1b[?" + flags + b"u")
        mark = viewer.send(tab)
        # Only the near plane moves, so the blocks may not change; the bar shows the mode.
        viewer.wait_for(b"Walk 1x", mark)
        return viewer

    # With release events a held movement key moves the first-person camera frame after frame until
    # its release. A release may never come after a paste, which arrives as plain bytes, or for a
    # key let go in another window, so a plain key and losing focus end the move too.
    def test_first_person_held_keys(self):
        for ending in (b"\x1b[119;1:3u", b"e", b"\x1b[O"):
            with self.subTest(ending=ending):
                viewer = self.walk()
                mark = viewer.send(b"\x1b[119;1:1;119u")
                viewer.wait_images(5, mark)
                viewer.send(ending)
                viewer.wait_quiet()
                self.quit(viewer, b"\x1b[113;1;113u")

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
                viewer = self.walk(flags, b"\x1b[9u" + release)
                time.sleep(0.3)
                viewer.send(tap)
                viewer.wait_quiet()
                self.quit(viewer)

    # A double-click on the model moves the pivot there, which turns the view; on the background
    # the bar says nothing was hit.
    def test_double_click_pivot(self):
        viewer = self.start_blocks()
        viewer.wait_quiet()
        mark = viewer.send(b"\x1b[<0;2;2M\x1b[<0;2;2m\x1b[<0;2;2M\x1b[<0;2;2m")
        viewer.wait_for(b"No surface under the cursor", mark)
        self.assertEqual(viewer.images(mark), [])
        mark = viewer.send(b"\x1b[<0;50;12M\x1b[<0;50;12m\x1b[<0;50;12M\x1b[<0;50;12m")
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # U turns the scene to +z up and frames it again.
    def test_up_axis_key(self):
        viewer = self.start("--graphics", "blocks")
        first = viewer.wait_frame(image_frame)
        time.sleep(0.3)
        mark = viewer.send(b"u")
        frame = viewer.wait_frame(image_frame, mark)
        self.assertNotEqual(frame, first)
        viewer.wait_for(b"Up axis: +z", mark)
        self.quit(viewer)

    def model_directory(self, names):
        """A fresh directory holding the moving triangle under each of `names`."""
        directory = self.temporary_directory()
        for name in names:
            (directory / name).write_text(moving_triangle())
        return directory

    # A directory opens its first model by name; ] and [ load the others in the background and
    # retitle the window.
    def test_file_keys(self):
        directory = self.model_directory(["a.gltf", "notes.txt"])
        # Turned, so its frame differs from the first file's.
        (directory / "b.gltf").write_text(moving_triangle(rotation=[0, 0, 0.7071068, 0.7071068]))
        viewer = self.start("--graphics", "blocks", "--animation", "none", model=directory)
        first = viewer.wait_frame(image_frame)
        viewer.wait_for(b"\x1b]2;a.gltf")
        mark = viewer.send(b"]")
        viewer.wait_for(b"\x1b]2;b.gltf", mark)
        self.assertNotEqual(viewer.wait_frame(image_frame, mark), first)
        mark = viewer.send(b"]")
        viewer.wait_for(b"\x1b]2;a.gltf", mark)
        self.quit(viewer)

    # A change on disk reloads the file and keeps the view; a file that no longer loads keeps the
    # old scene and says why. Ctrl+R reloads at once.
    def test_reload(self):
        directory = self.model_directory(["model.gltf"])
        model = directory / "model.gltf"
        viewer = self.start_blocks("--animation", "none", model=model)
        time.sleep(0.3)
        mark = viewer.send(b"\x1b[D")
        viewer.wait_frame(image_frame, mark)
        viewer.wait_quiet()
        mark = viewer.send(b"\x12")
        viewer.wait_for(b"Reloaded model.gltf", mark)
        # Blocks redraw only changed cells, so the turned view drawn again writes no image.
        time.sleep(0.3)
        self.assertEqual(viewer.images(mark), [])
        time.sleep(0.3)
        mark = viewer.size()
        model.write_text("{")
        later = time.time() + 5
        os.utime(model, (later, later))
        viewer.wait_for(b"model.gltf: ", mark)
        mark = viewer.size()
        model.write_text(moving_triangle())
        later += 5
        os.utime(model, (later, later))
        viewer.wait_for(b"Reloaded model.gltf", mark)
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
        viewer = self.start_blocks("--animation", "none", model=directory)
        os.mkfifo(directory / "fifo")
        later = time.time() + 5
        os.utime(directory / "fifo", (later, later))
        os.replace(directory / "fifo", model)
        viewer.wait_for(b"Loading a.gltf")
        mark = viewer.send(b"]")
        viewer.wait_for(b"Loading b.gltf", mark)
        self.end_fifo_read(model)
        viewer.wait_for(b"b.gltf: ", mark)
        self.end_fifo_read(model)
        self.quit(viewer)

    # Quitting gives the terminal back at once but waits for a load to notice; a signal ends that
    # wait. A FIFO nobody writes to never lets the load notice.
    def test_signals_end_the_wait_for_a_load_after_quitting(self):
        directory = self.model_directory(["a.gltf", "b.gltf"])
        viewer = self.start_blocks("--animation", "none", model=directory)
        # The directory's list takes regular files only, so the FIFO comes after it.
        os.mkfifo(directory / "fifo")
        os.replace(directory / "fifo", directory / "b.gltf")
        mark = viewer.send(b"]")
        viewer.wait_for(b"Loading b.gltf", mark)
        viewer.send(b"q")
        viewer.wait_for(ALT_LEAVE, mark)
        time.sleep(0.2)
        self.assert_restored(viewer)
        os.kill(viewer.pid, signal.SIGINT)
        self.assert_killed(viewer, signal.SIGINT)

    def start_screenshots(self, name):
        """The viewer saving screenshots as `name`, and their directory. Its path is longer than the
        bar, as macOS temporary directories are, and the bar's messages must still show."""
        models = self.model_directory(["model.gltf"])
        directory = models / ("d" * 70)
        directory.mkdir()
        viewer = self.start_blocks("--animation", "none", "--screenshot-size", "64x48", "--screenshot-file",
                                   directory / name, model=models / "model.gltf")
        return viewer, directory

    # Ctrl+P renders the view at --screenshot-size and names the file in the bar.
    def test_screenshot(self):
        viewer, directory = self.start_screenshots("{model}_{n}.png")
        mark = viewer.send(b"\x10")
        viewer.wait_for(b"Saved model_1.png", mark)
        self.assertEqual(read_png(directory / "model_1.png")[:2], (64, 48))
        mark = viewer.send(b"\x10")
        viewer.wait_for(b"Saved model_2.png", mark)
        self.quit(viewer)

    # Opening a FIFO nobody reads would freeze the viewer.
    def test_screenshot_into_a_fifo_is_refused(self):
        viewer, directory = self.start_screenshots("shot.png")
        os.mkfifo(directory / "shot.png")
        mark = viewer.send(b"\x10")
        viewer.wait_for(b"shot.png: not a regular file", mark)
        self.quit(viewer)

    # Job control around the whole viewer: the cases below stop, continue and end it in the ways a
    # shell and a terminal can. TOSTOP in the pty stops a background job that writes or changes
    # the modes, so a stray write shows as a stop report instead of the expected end.

    # Ctrl+Z while the startup query waits for its reply: the viewer stops on the normal screen and
    # queries again after fg, since late replies would belong to neither query.
    def test_suspend_during_the_startup_query(self):
        viewer = self.start(reply=None)
        viewer.wait_for(DSR)
        self.suspend(viewer)
        # The query runs on the alternate screen and leaves it before the stop.
        before = viewer.drained(0)
        self.assertGreater(before.rfind(ALT_LEAVE), before.rfind(ALT_ENTER))
        self.assert_restored(viewer)
        mark = viewer.size()
        viewer.command("fg")
        viewer.wait_for(DSR, mark)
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
        shell.wait_for(PROMPT)
        baseline = shell.shell_modes()
        mark = shell.size()
        job = shell.launch("--graphics", "blocks", "--no-input")
        shell.wait_frame(image_frame, mark)
        mark = shell.send(b"\x1b[122;5u" if kitty_keys else b"\x1a")
        shell.wait_for(PROMPT, mark)
        self.assertIn(leave_bytes(kitty_keys), shell.since(mark))
        self.assertEqual(shell.shell_modes(), baseline)
        mark = shell.send(b"fg\n")
        shell.wait_frame(image_frame, mark)
        self.assertIn(enter_bytes(kitty_keys), shell.since(mark))
        mark = shell.send(b"\x1b[113;1;113u" if kitty_keys else b"q")
        shell.wait_for(PROMPT, mark)
        with self.assertRaises(ProcessLookupError):
            os.kill(job, 0)
        mark = shell.send(b"printf 'JOB_RESULT=%s\\n' \"$?\"\n")
        shell.wait_for(b"JOB_RESULT=0\r\n", mark)
        shell.send(b"exit\n")
        self.assertEqual(shell.process.wait(timeout=TIMEOUT), 0)

    # Ctrl+Z again and again while frames stream and a drag is half sent: each stop restores the
    # terminal and each fg draws a whole frame.
    def test_suspend_repeats_during_spin_and_drag(self):
        viewer = self.start_blocks("--spin", "--max-fps", "30")
        for _ in range(3):
            mark = viewer.send(b"\x1b[<0;10;10M\x1b[<32;11;11M")
            viewer.wait_frame(image_frame, mark)
            viewer.send(b"\x1b[<32;")
            mark = viewer.size()
            self.suspend(viewer)
            viewer.wait_for(LEAVE, mark)
            self.assert_restored(viewer)
            self.resume(viewer)
        self.quit(viewer)

    # A job continued in the background stays off the terminal, and stops again on SIGTSTP.
    def test_background_continuation_leaves_the_terminal_alone(self):
        viewer = self.start_blocks("--spin", "--max-fps", "30", local_flags=termios.TOSTOP)
        self.suspend(viewer)
        viewer.wait_for(LEAVE)
        mark = viewer.size()
        viewer.command("bg")
        # A slow machine shows less of the background run here, which errs toward passing.
        time.sleep(0.3)
        self.assertEqual(viewer.drained(mark), b"")
        self.assert_restored(viewer)
        self.suspend(viewer)
        mark = viewer.size()
        self.assertEqual(viewer.drained(mark), b"")
        self.assert_restored(viewer)
        self.resume(viewer)
        self.quit(viewer)

    # Ctrl+Z while a frame waits for a terminal that stopped reading: the stop still comes, and
    # the cleanup ends the synchronized update the frame began.
    def test_suspend_closes_a_frame_cut_short(self):
        viewer = self.start_blocks("--spin", "--max-fps", "30", cols=512, rows=256)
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
        out = viewer.wait_for(LEAVE, mark)
        self.assertNotIn(SYNC_BEGIN, out[out.index(LEAVE):])
        whole = viewer.since(0)
        before = whole[:whole.index(LEAVE)]
        self.assertGreater(before.rfind(SYNC_END), before.rfind(SYNC_BEGIN))
        self.assert_restored(viewer)
        self.resume(viewer)
        self.quit(viewer)

    # Ctrl+Z while another program holds the output stopped (tcflow): the stop still comes with
    # the modes restored, and the output stays stopped, since only that program may restart it.
    # The cleanup the terminal never got comes before the viewer enters again. FreeBSD queues it
    # while the output is stopped, so the probe's write can come between the two.
    def test_suspend_with_output_paused(self):
        viewer = self.start_blocks(input_flags=termios.IXON)
        mark = viewer.size()
        viewer.pause_output()
        self.suspend(viewer)
        self.assert_restored(viewer)
        if FLUSH_KEEPS_OUTPUT_STOPPED:
            self.assertTrue(viewer.output_paused(mark))
        termios.tcflow(viewer.slave, termios.TCOON)
        viewer.command("fg")
        out = viewer.wait_for(ENTER, mark)
        self.assertIn(LEAVE, out[:out.index(ENTER)])
        viewer.wait_frame(image_frame, mark)
        self.quit(viewer)

    # SIGTERM while stopped, sent with SIGCONT in the background as a shell's kill does: the
    # viewer dies of it without taking the terminal back.
    def test_terminate_while_stopped(self):
        viewer = self.start_blocks("--spin", "--max-fps", "30", local_flags=termios.TOSTOP)
        self.suspend(viewer)
        viewer.wait_for(LEAVE)
        mark = viewer.size()
        viewer.command("term")
        self.assert_killed(viewer, signal.SIGTERM)
        self.assert_restored(viewer)
        self.assertEqual(viewer.drained(mark), b"")

    # SIGINT for a stopped viewer acts once it continues, in the foreground or the background: it
    # ends the viewer, which does not take the terminal back first.
    def test_interrupt_while_stopped(self):
        for line in ("fg", "bg"):
            with self.subTest(continued=line):
                viewer = self.start_blocks(local_flags=termios.TOSTOP)
                self.suspend(viewer)
                viewer.wait_for(LEAVE)
                mark = viewer.size()
                os.killpg(viewer.pid, signal.SIGINT)
                viewer.command(line)
                self.assert_killed(viewer, signal.SIGINT)
                self.assert_restored(viewer)
                self.assertEqual(viewer.drained(mark), b"")

    # The same after the output was stopped by another program during the suspend: the cleanup
    # could not reach the terminal then, so the dying viewer sends it once the output runs again.
    def test_terminate_while_stopped_after_a_stalled_cleanup(self):
        viewer = self.start_blocks(input_flags=termios.IXON, local_flags=termios.TOSTOP)
        mark = viewer.size()
        viewer.pause_output()
        self.suspend(viewer)
        self.assert_restored(viewer)
        if FLUSH_KEEPS_OUTPUT_STOPPED:
            self.assertTrue(viewer.output_paused(mark))
        termios.tcflow(viewer.slave, termios.TCOON)
        viewer.command("term")
        self.assert_killed(viewer, signal.SIGTERM)
        self.assert_restored(viewer)
        out = viewer.wait_for(LEAVE, mark)
        self.assertNotIn(ALT_ENTER, out)

    # SIGTERM for a viewer stopped in its startup query: it dies without ever entering the terminal,
    # and the handler sends the query's leave that the stopped output held back.
    def test_terminate_while_stopped_in_the_startup_query(self):
        viewer = self.start(reply=None, input_flags=termios.IXON, local_flags=termios.TOSTOP)
        viewer.wait_for(DSR)
        mark = viewer.size()
        viewer.pause_output()
        self.suspend(viewer)
        self.assert_restored(viewer)
        self.assertTrue(viewer.output_paused(mark))
        termios.tcflow(viewer.slave, termios.TCOON)
        viewer.command("term")
        self.assert_killed(viewer, signal.SIGTERM)
        self.assert_restored(viewer)
        out = viewer.drained(0)
        self.assertNotIn(ALT_LEAVE, out[:mark])
        self.assertGreater(out.rfind(ALT_LEAVE), out.rfind(ALT_ENTER))

    # fg while another program holds the output stopped: the viewer waits to enter the terminal,
    # and SIGTERM still ends it with the modes restored.
    def test_terminate_during_a_paused_continuation(self):
        viewer = self.start_blocks(input_flags=termios.IXON)
        self.suspend(viewer)
        viewer.wait_for(LEAVE)
        viewer.pause_output()
        viewer.command("fg")
        end = time.monotonic() + TIMEOUT
        while not viewer.raw():
            self.assertLess(time.monotonic(), end, "the viewer never took the terminal back")
            time.sleep(0.02)
        os.kill(viewer.pid, signal.SIGTERM)
        self.assert_killed(viewer, signal.SIGTERM)
        self.assert_restored(viewer)
        termios.tcflow(viewer.slave, termios.TCOON)

    # Termination signals restore the terminal before the viewer dies of them, and the cleanup
    # is the last thing it writes. Q and SIGINT are test_session's and test_ctrl_c's.
    def test_termination_signals_restore_the_terminal(self):
        for number in (signal.SIGTERM, signal.SIGQUIT, signal.SIGHUP):
            with self.subTest(signal=number):
                viewer = self.start_blocks()
                mark = viewer.size()
                os.kill(viewer.pid, number)
                self.assert_killed(viewer, number)
                self.assert_restored(viewer)
                viewer.wait_for(ends_restored, mark)

    # SIGTERM while a frame waits for a terminal that stopped reading: the cleanup still arrives
    # once the terminal reads again, after a stall longer than a suspend would wait.
    def test_termination_with_stalled_output(self):
        viewer = self.start("--graphics", "blocks", cols=512, rows=256, pause_at=ENTER)
        viewer.wait_for(ENTER)
        # The first frame fills the pty and blocks; a slow machine may not reach it yet, which
        # errs toward passing.
        time.sleep(0.2)
        mark = viewer.size()
        os.kill(viewer.pid, signal.SIGTERM)
        time.sleep(0.2)
        viewer.reading.set()
        self.assert_killed(viewer, signal.SIGTERM)
        self.assert_restored(viewer)
        viewer.wait_for(ends_restored, mark)


if __name__ == "__main__":
    support.main()
