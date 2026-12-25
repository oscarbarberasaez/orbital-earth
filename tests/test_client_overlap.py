"""A map's floats asked for ahead (EarthLightLoop with an EarthServer's environment_async, raw)
and a large frame sent to compose before the map's answer is read: the server writes the map
before it reads the frame, the client writes the frame before it reads the map. The server's
own Session serves a stand-in renderer (no GPU, no render); the client runs in a subprocess
with a deadline, its server killed with it if it is not met.

The pipe reproduces the block (without the reading aside it hangs at the map's step, on Windows
and on Linux); TCP is a smoke test of the same code: no socket tried so far has filled with these
sizes, so it passes either way.

Then, in process with a stand-in for the server's pipe (an OS pipe the test writes the answers
to), the reading aside's edges, step by step: the server's end while several answers are owed,
a reading thread that cannot start, and a wait interrupted while it takes an answer read aside
(the session given up, its close not held by the thread still reading); a send interrupted in
its preamble (between its counts, in the making of its thread, in its own undoing).

Last, with a stand-in server in a subprocess (the protocol's lines and bytes, no orbital-worlds
code), through the pipe and TCP: a request cut in the middle of its bytes gives the session up
without a quit after it (which the server would take for the rest of the bytes, and hang), and
its close ends the server, killed if it does not end by itself, with a thread reading aside or
none."""

import contextlib
import io
import json
import os
import queue
import signal
import subprocess
import sys
import threading
import types
from pathlib import Path

import pytest

import orbital_worlds.client as client

REPO = Path(__file__).resolve().parents[1]

SERVER = r'''
import sys

import numpy as np
import torch

sys.path.insert(0, {repo!r})
import orbital_worlds.server as server

torch.set_num_threads(1)


class Renderer:
    """A stand-in: map k (from 1) filled with k, the Earth a flat 0.25, white 1."""

    class camera_model:
        k = (1.0, 1.0, 1.0)

    device = "cpu"
    maps = 0

    def environment(self, position, utc, axes, width):
        Renderer.maps += 1
        return np.full((width // 2, width, 3), float(Renderer.maps), np.float32)

    def render(self, camera, utc, scale=1.0, supersample=1, as_tensor=True):
        return torch.full((camera.height, camera.width, 3), 0.25)

    def sequence_white(self, composed, camera, utc, alpha, **settings):
        return 1.0

    def white(self, composed, camera, utc, alpha):
        return 1.0

    def to_srgb(self, composed, camera, utc, alpha=None, white=1.0):
        return (composed.clamp(0, 1) * 255).round().to(torch.uint8).numpy()


out = sys.stdout.buffer
sys.stdout = sys.stderr
server.Session(Renderer()).run(sys.stdin.buffer, out)
'''

CLIENT = r'''
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, {repo!r})
from orbital_worlds.client import EarthLightLoop, EarthServer
from orbital_worlds.steps import Step, demo_steps

folder, transport, width, box = Path({folder!r}), {transport!r}, {width!r}, {box!r}
W, H = 640, 480
K = np.array([[500.0, 0, W / 2], [0, 500.0, H / 2], [0, 0, 1]])
server = EarthServer([sys.executable, str(folder / "server.py")], transport=transport)
(folder / "server.pid").write_text(str(server.proc.pid), encoding="utf-8")
prepared = []


def prepare(path, radiance):
    prepared.append((path.name, None if radiance is None else
                     [list(radiance.shape), float(radiance.min()), float(radiance.max())],
                     threading.current_thread() is threading.main_thread()))
    return path.name


loop = EarthLightLoop(server.environment, folder / "maps", every=1.0, width=width,
                      start=server.environment_async, prepare=prepare, raw=True)
frames, maps, t0 = [], [], time.perf_counter()
for i, d in enumerate(demo_steps(seconds=2.5, fps=4.0)):
    step = Step.from_dict(d, i)
    path, new = loop.at(step)
    maps.append([path.name, new, loop.prepared])
    print(step.name, "composing", file=sys.stderr, flush=True)
    earth = server.earth(step.world_from_camera, K, W, H, step.stage, step.utc, scale=1.0)
    rgba = np.zeros((H, W, 4), np.float32)
    rgba[40:40 + box, 60:60 + box] = [(i + 1) / 32, 0.5, 0.75, 1.0]  # frame i's colour
    a = server.compose(step.world_from_camera, K, W, H, step.stage, step.utc, rgba,
                       [1.0, 1.0, 1.0], scale=1.0, earth=earth, reply="raw", sequence="s",
                       dt=0.25)
    rgb = a["rgb"]
    frames.append([step.name, a["earth_reused"], rgb[40 + box // 2, 60 + box // 2].tolist(),
                   rgb[5, 5].tolist(), [int(v) for v in rgb.shape]])
loop.close()
seconds = time.perf_counter() - t0
transport_used = server.transport
server.close()
state = {{"pending": server._pending, "done": len(server._done),
         "arrived": len(server._arrived), "earths": len(server._earths),
         "aside": getattr(server, "_aside", 0), "owed": getattr(server, "_owed", 0),
         "server_exit": server.proc.returncode,
         "threads": sorted(t.name for t in threading.enumerate()
                           if t is not threading.main_thread())}}
print(json.dumps({{"seconds": seconds, "transport": transport_used, "frames": frames,
                  "maps": maps, "prepared": prepared, "state": state}}))
'''


def _kill(pid):
    with contextlib.suppress(OSError):
        os.kill(pid, signal.SIGTERM if os.name == "nt" else signal.SIGKILL)


def run_client(folder, transport, width=1024, box=300, timeout=90.0):
    """The client's report, or a failure if it does not finish within `timeout` s (it and its
    server killed then)."""
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "server.py").write_text(SERVER.format(repo=str(REPO)), encoding="utf-8")
    script = folder / "client.py"
    script.write_text(CLIENT.format(repo=str(REPO), folder=str(folder), transport=transport,
                                    width=width, box=box), encoding="utf-8")  # fmt: skip
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
           "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}  # fmt: skip
    proc = subprocess.Popen([sys.executable, str(script)], stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, env=env)  # fmt: skip
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        pid = folder / "server.pid"
        if pid.exists():
            _kill(int(pid.read_text(encoding="utf-8")))
        proc.kill()
        _, err = proc.communicate()
        last = err.decode("utf-8", "replace").strip().splitlines()[-1:]
        pytest.fail(f"the client did not finish in {timeout} s ({transport}): blocked at {last}")
    assert proc.returncode == 0, err.decode("utf-8", "replace")[-3000:]
    return json.loads(out.decode("utf-8").strip().splitlines()[-1])


# "pipe" reproduces the block; "tcp" is a smoke test (see the module)
@pytest.mark.parametrize("transport", ["pipe", "tcp"])
def test_a_large_frame_sent_while_a_map_is_owed_does_not_block(tmp_path, transport):
    report = run_client(tmp_path / transport, transport)
    assert report["transport"].startswith(transport)
    # every answer went to its own request: frame i's colour in its box, the Earth around it,
    # the Earth rendered ahead for it used
    frames = report["frames"]
    assert len(frames) == 10
    for i, (name, reused, inside, outside, shape) in enumerate(frames):
        assert name == f"frame{i:04d}" and reused and shape == [480, 640, 3]
        assert inside == [round(255 * (i + 1) / 32), 128, 191] and outside == [64, 64, 64]
    # the maps: the first made in the loop, then asked for ahead (raw, 1024 x 512) at frames 4
    # and 8 and used from the step after, each prepared once, from its own floats
    news = [m[1] for m in report["maps"]]
    assert news == [True, False, False, False, False, True, False, False, False, True]
    names = ["env00000.hdr"] * 5 + ["env00001.hdr"] * 4 + ["env00002.hdr"]
    assert [m[0] for m in report["maps"]] == names
    assert report["prepared"] == [
        ["env00000.hdr", None, True],
        ["env00001.hdr", [[512, 1024, 3], 2.0, 2.0], False],
        ["env00002.hdr", [[512, 1024, 3], 3.0, 3.0], False]]  # fmt: skip
    # nothing left behind: no answer kept or owed, no thread, the server ended cleanly
    assert report["state"] == {"pending": [], "done": 0, "arrived": 0, "earths": 0,
                               "aside": 0, "owed": 0, "server_exit": 0,
                               "threads": []}  # fmt: skip


class FakeProc:
    """The server's process for EarthServer: its stdout an OS pipe whose other end the test
    writes the answers to (and closes: the server's end), its stdin kept."""

    pid = 0

    def __init__(self, command, stdin=None, stdout=None):
        r, self.w = os.pipe()
        self.stdout, self.stdin, self.returncode = os.fdopen(r, "rb"), io.BytesIO(), None
        self.answer({"k_rgb": [1.0, 1.0, 1.0], "protocol": 2})

    def answer(self, message):
        os.write(self.w, json.dumps(message).encode("utf-8") + b"\n")

    def end(self):
        if self.w is not None:
            os.close(self.w)
            self.w = None

    def sent(self):
        return [json.loads(line) for line in self.stdin.getvalue().splitlines()]

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        self.end()
        self.returncode = 0
        return 0


@pytest.fixture
def fake(monkeypatch):
    procs = []

    def popen(command, stdin=None, stdout=None):
        procs.append(FakeProc(command))
        return procs[-1]

    monkeypatch.setattr(client.subprocess, "Popen", popen)
    yield lambda: (client.EarthServer(["serve"]), procs[-1])
    for proc in procs:
        proc.end()
        proc.stdout.close()


def others():
    return [t for t in threading.enumerate() if t.name == "orbital-worlds-answers"]


class HeldAfterError:
    """The answers' queue, holding the reading thread just after it puts the server's end
    (until `release`): where it stands when the waiting thread raises that end. A `get` that
    would hang fails in 5 s instead (queue.Empty)."""

    def __init__(self):
        self.q, self.put_error, self.release = queue.SimpleQueue(), threading.Event(), \
            threading.Event()  # fmt: skip

    def put(self, item):
        self.q.put(item)
        if isinstance(item, BaseException):
            self.put_error.set()
            assert self.release.wait(10.0)

    def get(self):
        return self.q.get(timeout=5.0)

    def empty(self):
        return self.q.empty()


def test_the_server_ending_while_answers_are_owed_raises_at_every_wait(fake):
    server, proc = fake()
    held = server._ahead = HeldAfterError()
    tickets = [server.send(op="a", i=i) for i in range(4)]  # 0-2 read aside, 3 not
    assert server._aside == 3 and server._reader is not None
    proc.answer({"op": "a", "i": 0})  # the first answer comes, then the server's end
    proc.end()
    assert held.put_error.wait(5.0)  # the thread holds there, the end put, not returned
    reader = server._reader
    assert reader.is_alive()
    assert server.wait(tickets[0]) == {"op": "a", "i": 0}  # no answer lost before the end
    with pytest.raises(RuntimeError, match="serve ended"):
        server.wait(tickets[1])  # the end itself, from the queue
    with pytest.raises(RuntimeError, match="serve ended"):
        server.wait(tickets[2])  # the next wait: the end already published, not a hang
    with pytest.raises(RuntimeError, match="serve ended"):
        server.wait(tickets[3])  # not read aside, nor read at all: the end already known
    held.release.set()
    reader.join(5.0)
    assert not reader.is_alive()
    server.close()
    assert server._pending == [] and server._aside == 0 and others() == []


def test_a_reading_thread_that_cannot_start_leaves_the_answers_to_the_waiting_one(fake,
                                                                                  monkeypatch):
    server, proc = fake()

    class Unstartable(threading.Thread):
        def start(self):
            raise RuntimeError("can't start new thread")

    first = server.send(op="a")
    monkeypatch.setattr(client, "threading", types.SimpleNamespace(Thread=Unstartable))
    with pytest.raises(RuntimeError, match="can't start new thread"):
        server.send(op="b")
    # nothing sent nor owed: the answer already owed is read where it is waited for
    assert [m["op"] for m in proc.sent()] == ["a"]
    assert server._pending == [first] and server._aside == 0 and server._owed == 0
    assert not server._reading and server._reader is None
    proc.answer({"op": "a"})
    assert server.wait(first) == {"op": "a"}
    monkeypatch.setattr(client, "threading", threading)  # the thread starts again
    proc.answer({"op": "b"})
    proc.answer({"op": "c"})
    b, c = server.send(op="b"), server.send(op="c")
    assert server.wait(c) == {"op": "c"} and server.wait(b) == {"op": "b"}
    proc.end()
    server.close()
    assert server._pending == [] and server._aside == 0 and others() == []


def within(fn, seconds=5.0):
    """`fn()` in another thread: its result or its error, a failure if it hangs."""
    done = {}

    def call():
        try:
            done["value"] = fn()
        except BaseException as e:  # raised in the test's thread
            done["error"] = e

    t = threading.Thread(target=call, daemon=True)
    t.start()
    t.join(seconds)
    if t.is_alive():
        pytest.fail(f"hung for {seconds} s")
    if "error" in done:
        raise done["error"]
    return done["value"]


def test_an_interrupt_once_the_reading_thread_began_leaves_the_answers_to_it(fake, monkeypatch):
    server, proc = fake()
    began, read = threading.Event(), server._read_message

    def reading():  # the thread past its start, about to read the answer owed
        began.set()
        return read()

    server._read_message = reading

    class InterruptedAfter(threading.Thread):  # a Ctrl+C in start, the thread running
        def start(self):
            super().start()
            assert began.wait(5.0)
            raise KeyboardInterrupt

    first = server.send(op="a")
    monkeypatch.setattr(client, "threading", types.SimpleNamespace(Thread=InterruptedAfter))
    with pytest.raises(KeyboardInterrupt):
        server.send(op="b")
    monkeypatch.setattr(client, "threading", threading)
    # nothing sent; the answer owed is the thread's, counted once (undone, _owed was -1 and the
    # thread read on, taking the answers waited for here)
    reader = server._reader
    assert [m["op"] for m in proc.sent()] == ["a"]
    assert server._pending == [first] and server._aside == 1 and server._owed == 0
    assert reader is not None and reader.is_alive()
    proc.answer({"op": "a"})
    assert within(lambda: server.wait(first)) == {"op": "a"}
    reader.join(5.0)
    assert not reader.is_alive() and not server._reading
    proc.answer({"op": "b"})
    proc.answer({"op": "c"})
    b, c = server.send(op="b"), server.send(op="c")
    assert within(lambda: server.wait(c)) == {"op": "c"} and server.wait(b) == {"op": "b"}
    proc.end()
    within(server.close)
    assert server._pending == [] and server._aside == 0 and server._owed == 0 and others() == []


def test_an_interrupt_before_the_reading_thread_began_undoes_its_start(fake, monkeypatch):
    server, proc = fake()
    gate, late = threading.Event(), []

    class InterruptedBefore(threading.Thread):  # a Ctrl+C in start, the thread not yet begun
        def run(self):
            assert gate.wait(5.0)
            super().run()

        def start(self):
            late.append(self)
            super().start()
            raise KeyboardInterrupt

    first = server.send(op="a")
    monkeypatch.setattr(client, "threading", types.SimpleNamespace(Thread=InterruptedBefore))
    with pytest.raises(KeyboardInterrupt):
        server.send(op="b")
    monkeypatch.setattr(client, "threading", threading)
    assert [m["op"] for m in proc.sent()] == ["a"]
    assert server._pending == [first] and server._aside == 0 and server._owed == 0
    assert not server._reading and server._reader is None
    began, read = threading.Event(), server._read_message

    def reading():
        began.set()
        return read()

    server._read_message = reading
    b = server.send(op="b")  # another thread reads the answer owed
    assert began.wait(5.0)
    reader = server._reader
    gate.set()  # the first begins late, while it reads: it reads nothing, changes nothing
    late[0].join(5.0)
    assert not late[0].is_alive() and reader.is_alive() and server._reading
    assert server._aside == 1 and server._owed == 0
    proc.answer({"op": "a"})
    proc.answer({"op": "b"})
    proc.answer({"op": "c"})
    c = server.send(op="c")
    assert within(lambda: server.wait(first)) == {"op": "a"}
    assert within(lambda: server.wait(c)) == {"op": "c"} and server.wait(b) == {"op": "b"}
    proc.end()
    within(server.close)
    assert server._pending == [] and server._aside == 0 and others() == []


def test_a_line_read_aside_that_is_no_answer_gives_none_after_it_to_another_request(fake):
    server, proc = fake()
    tickets = [server.send(op="a", i=i) for i in range(4)]  # 0-2 read aside, 3 not
    reader = server._reader
    proc.answer({"op": "a", "i": 0})
    os.write(proc.w, b"not an answer\n")  # answer 1 garbled, where the next begins unknown
    proc.answer({"op": "a", "i": 2})
    proc.answer({"op": "a", "i": 3})
    reader.join(5.0)
    assert not reader.is_alive() and server._ended is not None
    assert within(lambda: server.wait(tickets[0])) == {"op": "a", "i": 0}
    for t in tickets[1:]:  # 3 too: the line after the garbled one not taken for its answer
        with pytest.raises(RuntimeError, match="could not be") as raised:
            within(lambda t=t: server.wait(t))
        assert isinstance(raised.value.__cause__, ValueError)  # the JSON's error
    with pytest.raises(RuntimeError, match="could not be"):
        server.send(op="b")  # its answer could not be told apart either
    assert [m.get("i", m["op"]) for m in proc.sent()] == [0, 1, 2, 3]
    within(server.close)  # the pipe's end closed: no hang
    assert server._pending == [] and server._aside == 0 and others() == []
    assert proc.stdout.closed


def test_a_line_read_where_waited_for_that_is_no_answer_ends_the_reading(fake):
    server, proc = fake()
    first = server.send(op="a")
    os.write(proc.w, b"{not an answer\n")
    proc.answer({"op": "b"})  # would be taken for the next request's
    with pytest.raises(ValueError):
        within(lambda: server.wait(first))  # the JSON's error, as before
    with pytest.raises(RuntimeError, match="could not be"):
        server.send(op="b")
    assert [m["op"] for m in proc.sent()] == ["a"]
    within(server.close)
    assert server._pending == [] and others() == []


def test_an_error_answer_read_aside_leaves_the_others_theirs(fake):
    server, proc = fake()
    a, b, c = server.send(op="a"), server.send(op="b"), server.send(op="c")  # a, b aside
    proc.answer({"error": "ValueError('a')"})
    proc.answer({"op": "b"})
    proc.answer({"op": "c"})
    with pytest.raises(RuntimeError, match=r"orbital-worlds serve: ValueError\('a'\)"):
        within(lambda: server.wait(a))
    assert within(lambda: server.wait(b)) == {"op": "b"}
    assert within(lambda: server.wait(c)) == {"op": "c"}
    assert server._ended is None
    proc.answer({"op": "d"})
    assert within(lambda: server.request(op="d")) == {"op": "d"}
    proc.end()
    within(server.close)
    assert server._pending == [] and server._aside == 0 and others() == []


class Counted:
    """The answers' queue: `arrived` set once `n` items are put; its first `get` interrupted
    with `interrupt` (a Ctrl+C while the waiting thread blocks for an answer read aside). A
    `get` that would hang fails in 5 s instead (queue.Empty)."""

    def __init__(self, n, interrupt):
        self.q, self.n, self.arrived, self.interrupt = queue.SimpleQueue(), n, \
            threading.Event(), interrupt  # fmt: skip

    def put(self, item):
        self.q.put(item)
        if self.q.qsize() >= self.n:
            self.arrived.set()

    def get(self):
        if self.interrupt:
            self.interrupt = False
            raise KeyboardInterrupt
        return self.q.get(timeout=5.0)

    def empty(self):
        return self.q.empty()


@pytest.mark.parametrize("where", ["in the queue's get", "after it"])
def test_an_interrupted_wait_gives_the_session_up_and_its_close_does_not_hang(fake, where):
    server, proc = fake()
    ahead = server._ahead = Counted(2, interrupt=where == "in the queue's get")
    if where == "after it":  # the answer taken from the queue, lost before it is kept
        noted = server._noted

        def interrupted(message):
            server._noted = noted
            raise KeyboardInterrupt

        server._noted = interrupted
    tickets = [server.send(op="a", i=i) for i in range(4)]  # 0-2 read aside, 3 not
    reader = server._reader
    proc.answer({"op": "a", "i": 0})
    proc.answer({"op": "a", "i": 1})  # answer 2 never comes: the thread blocks on the pipe
    assert ahead.arrived.wait(5.0)
    with pytest.raises(KeyboardInterrupt):
        within(lambda: server.wait(tickets[0]))
    # answer 0 left in the queue (or lost): none is handed to ticket 1 (answer 0 before the
    # fix, or 1 for ticket 0's next wait), nor to any request sent after
    for t in tickets[1:]:
        with pytest.raises(RuntimeError, match="start another EarthServer") as raised:
            within(lambda t=t: server.wait(t))
        assert isinstance(raised.value.__cause__, KeyboardInterrupt)
    with pytest.raises(RuntimeError, match="could not be"):
        within(lambda: server.wait(tickets[0]))
    with pytest.raises(RuntimeError, match="could not be"):
        server.send(op="b")
    assert [m.get("i", m["op"]) for m in proc.sent()] == [0, 1, 2, 3]
    assert reader.is_alive()  # still blocked reading answer 2
    # a server that ends neither at its requests' end nor in time: killed, the thread then sees
    # its answers' end; nothing waits for the thread's read on the pipe it holds
    killed = []

    def wait(timeout=None):
        if proc.w is not None:
            raise subprocess.TimeoutExpired("serve", timeout)
        proc.returncode = -9
        return -9

    def kill():
        killed.append(True)
        proc.end()

    proc.wait, proc.kill = wait, kill
    within(server.close, seconds=10.0)
    assert killed == [True] and proc.returncode == -9
    reader.join(5.0)
    assert not reader.is_alive() and others() == [] and proc.stdout.closed
    assert isinstance(server._ended, KeyboardInterrupt)  # the first reason kept


class CutAfterLock:
    """The session's lock, a Ctrl+C as the test's thread leaves it once `armed`: in send,
    the counts changed (`_owed`, `_reading`), `_aside` not yet."""

    def __init__(self, lock):
        self.lock, self.armed = lock, False

    def __enter__(self):
        return self.lock.__enter__()

    def __exit__(self, *exc):
        self.lock.__exit__(*exc)
        if self.armed and threading.current_thread() is threading.main_thread():
            self.armed = False
            raise KeyboardInterrupt


@pytest.mark.parametrize("reading", ["a thread reading", "none reading"])
def test_an_interrupt_between_a_sends_counts_gives_the_session_up(fake, reading):
    server, proc = fake()
    cut = server._lock = CutAfterLock(server._lock)
    tickets = [server.send(op="a")]
    if reading == "a thread reading":  # its owed answers counted, not yet its `_aside`: it
        tickets.append(server.send(op="b"))  # would read them, and the waiting thread too
        assert server._reader.is_alive()
    cut.armed = True
    with pytest.raises(KeyboardInterrupt):
        server.send(op="c")
    # nothing more sent nor read here; no answer handed out (before: two readers of the pipe,
    # or a reading never started that the next waits would wait for, for ever)
    assert [m["op"] for m in proc.sent()] == ["a", "b"][:len(tickets)]
    assert isinstance(server._ended, KeyboardInterrupt) and server._given_up
    with pytest.raises(RuntimeError, match="could not be"):
        server.send(op="d")
    for t in tickets:
        with pytest.raises(RuntimeError, match="start another EarthServer"):
            within(lambda t=t: server.wait(t))
    within(server.close, seconds=10.0)
    assert others() == [] and proc.stdout.closed and proc.returncode == 0


def test_an_interrupt_making_the_reading_thread_undoes_the_send(fake, monkeypatch):
    server, proc = fake()

    class Unmade(threading.Thread):  # a Ctrl+C in Thread(...), the counts changed
        def __init__(self, *args, **kwargs):
            raise KeyboardInterrupt

    first = server.send(op="a")
    monkeypatch.setattr(client, "threading", types.SimpleNamespace(Thread=Unmade))
    with pytest.raises(KeyboardInterrupt):
        server.send(op="b")
    monkeypatch.setattr(client, "threading", threading)
    # nothing sent nor owed, nothing given up: the answer owed is read where it is waited for
    assert [m["op"] for m in proc.sent()] == ["a"]
    assert server._pending == [first] and server._aside == 0 and server._owed == 0
    assert not server._reading and server._reader is None and server._starting is None
    assert server._ended is None and not server._sending
    proc.answer({"op": "a"})
    assert within(lambda: server.wait(first)) == {"op": "a"}
    proc.answer({"op": "b"})
    proc.answer({"op": "c"})
    b, c = server.send(op="b"), server.send(op="c")
    assert within(lambda: server.wait(c)) == {"op": "c"} and server.wait(b) == {"op": "b"}
    proc.end()
    within(server.close)
    assert server._pending == [] and server._aside == 0 and others() == []


def test_a_send_cut_short_in_its_own_undoing_gives_the_session_up_at_its_next_use(fake):
    server, proc = fake()

    class Failing(io.BytesIO):
        def write(self, data):
            raise KeyboardInterrupt

    def undoing(*args):  # a second Ctrl+C at the start of the handling of the first
        raise KeyboardInterrupt

    first = server.send(op="a")
    server._tx, server._send_failed = Failing(), undoing
    with pytest.raises(KeyboardInterrupt):
        server.send(op="b")
    assert server._sending and server._ended is None  # nothing recorded but the send's start
    with pytest.raises(RuntimeError, match="cut short"):
        server.send(op="c")
    with pytest.raises(RuntimeError, match="start another EarthServer"):
        within(lambda: server.wait(first))
    within(server.close, seconds=10.0)
    assert others() == [] and proc.stdout.closed


# a stand-in for `orbital-worlds serve` in a subprocess: the protocol's lines and bytes, each
# request answered with what it got ("hold": never answered), the TCP move; its log (what it
# read) in argv[2]. "polite" ends at its requests' end; "stubborn" does not (it waits to be
# killed, a minute at most)
DOUBLE = r'''
import json
import socket
import sys
import time

mode, log = sys.argv[1], open(sys.argv[2], "a", encoding="utf-8", buffering=1)
kept = []


def say(message, out):
    out.write(json.dumps(message).encode("utf-8") + b"\n")
    out.flush()


def tcp(req, tx):
    listener = socket.create_server(("127.0.0.1", 0))
    say({"port": listener.getsockname()[1], "hosts": ["127.0.0.1"],
         "platform": sys.platform}, tx)
    listener.settimeout(10.0)
    conn, _ = listener.accept()
    listener.close()
    conn.settimeout(None)
    kept.append(conn)
    rx = conn.makefile("rb")
    say({"tcp": rx.readline().strip() == str(req["token"]).encode("utf-8")}, tx)
    return rx, conn.makefile("wb")


def serve(rx, tx):
    while True:
        line = rx.readline()
        if not line:
            log.write("eof\n")
            return
        req = json.loads(line)
        log.write(f"op {req['op']}\n")
        n = int(req.get("payload") or 0)
        got = rx.read(n) if n else b""
        if len(got) < n:
            log.write(f"cut {len(got)} {n}\n")
            return
        if req["op"] == "tcp":
            rx, tx = tcp(req, tx)
            continue
        if req["op"] != "hold":
            say({"op": req["op"], "got": len(got)}, tx)
        if req["op"] == "quit":
            return


say({"k_rgb": [1.0, 1.0, 1.0], "protocol": 2}, sys.stdout.buffer)
serve(sys.stdin.buffer, sys.stdout.buffer)
log.write("end\n")
if mode == "stubborn":
    time.sleep(60)
'''

BIG, CUT = 1 << 16, 1000  # a request's bytes, cut after CUT of them


class CutWriter:
    """The client's writer, a Ctrl+C in the middle of a request's bytes: CUT of them out (and
    flushed: the server has them), then the interrupt."""

    def __init__(self, tx):
        self.tx, self.cut = tx, False

    def write(self, data):
        data = memoryview(data).cast("B")
        if len(data) == BIG and not self.cut:
            self.cut = True
            self.tx.write(data[:CUT])
            self.tx.flush()
            raise KeyboardInterrupt
        return self.tx.write(data)

    def flush(self):
        return self.tx.flush()

    def close(self):
        return self.tx.close()


@pytest.fixture
def double(tmp_path, monkeypatch):
    """EarthServer on the stand-in (`mode`, `transport`); the stand-in killed after the test if
    it still runs (the one this test started, no other)."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    script, servers = tmp_path / "double.py", []
    script.write_text(DOUBLE, encoding="utf-8")

    def start(mode, transport):
        log = tmp_path / "double.log"
        server = client.EarthServer([sys.executable, str(script), mode, str(log)],
                                    transport=transport)  # fmt: skip
        servers.append(server)
        return server, log

    yield start
    for server in servers:
        if server.proc.poll() is None:
            server.proc.kill()
            server.proc.wait(timeout=10)


@pytest.mark.parametrize("mode", ["polite", "stubborn"])
@pytest.mark.parametrize("reader", ["no reader", "a reader"])
@pytest.mark.parametrize("transport", ["pipe", "tcp"])
def test_a_request_cut_in_its_bytes_gives_the_session_up_and_its_close_ends_the_server(
        double, transport, reader, mode):  # fmt: skip
    server, log = double(mode, transport)
    assert server.transport.startswith(transport)
    server._grace = 0.5
    tickets = []
    if reader == "a reader":  # an answer owed that never comes: a thread reads it aside, held
        tickets.append(server.send(op="hold"))
    server._tx = CutWriter(server._tx)
    with pytest.raises(KeyboardInterrupt):
        server.send(payload=b"\x01" * BIG, op="big")
    if reader == "a reader":
        assert server._reader.is_alive()
    else:
        assert server._reader is None
    assert isinstance(server._ended, KeyboardInterrupt) and server._given_up
    with pytest.raises(RuntimeError, match="could not be"):
        server.send(op="after")
    for t in tickets:
        with pytest.raises(RuntimeError, match="start another EarthServer"):
            within(lambda t=t: server.wait(t))
    # no quit after the cut (taken for the rest of the bytes, it would hold the server and the
    # close waiting for its answer): the server sees its requests' end there, and ends, or is
    # killed `_grace` s later
    within(server.close, seconds=20.0)
    assert server.proc.returncode is not None
    assert (server.proc.returncode == 0) == (mode == "polite")
    assert others() == []
    read = log.read_text(encoding="utf-8").splitlines()
    ops = ["op tcp"] if transport == "tcp" else []
    ops += ["op hold"] if reader == "a reader" else []
    assert read == ops + ["op big", f"cut {CUT} {BIG}", "end"]
