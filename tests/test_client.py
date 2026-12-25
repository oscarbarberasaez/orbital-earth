import json
import sys
from datetime import timedelta

import pytest

from orbital_worlds.client import EarthLightLoop, EngineSession
from orbital_worlds.server import local_path
from orbital_worlds.steps import Step, demo_steps


def test_windows_paths_are_read_under_mnt_on_linux(monkeypatch):
    monkeypatch.setattr(sys, "platform", "linux")
    assert local_path(r"C:\Users\me\runs\env.hdr") == "/mnt/c/Users/me/runs/env.hdr"
    assert local_path("D:/earth/globe") == "/mnt/d/earth/globe"
    assert local_path("/home/me/globe") == "/home/me/globe"
    monkeypatch.setattr(sys, "platform", "win32")
    assert local_path(r"C:\Users\me") == r"C:\Users\me"


def test_the_earth_light_is_made_for_the_step_and_held_for_its_period(tmp_path):
    made = []

    def make(frame, utc, width, out):
        made.append((utc, width, out.name))
        return out

    loop = EarthLightLoop(make, tmp_path, every=1.0, width=64)
    steps = [Step.from_dict(d, i) for i, d in enumerate(demo_steps(seconds=2.5, fps=4.0))]
    new = [loop.at(s)[1] for s in steps]
    assert new == [True, False, False, False, True, False, False, False, True, False]
    assert [m[0] for m in made] == [steps[0].utc, steps[4].utc, steps[8].utc]
    assert made[0][1:] == (64, "env00000.hdr")
    every_step = EarthLightLoop(make, tmp_path, every=0.0)
    assert all(every_step.at(s)[1] for s in steps[:3])
    assert steps[4].when - steps[0].when == timedelta(seconds=1)


def test_an_engine_session_feeds_steps_and_reads_the_answers_through_its_log(tmp_path):
    # a stand-in engine: logs freely on its standard output, answers each step
    engine = tmp_path / "engine.py"
    repo = str(__import__("pathlib").Path(__file__).resolve().parents[1])
    lines = ["import json, sys",
             f"sys.path.insert(0, {repo!r})",
             "from orbital_worlds.steps import read_steps, reply",
             "print('engine banner')",
             "for s in read_steps('-'):",
             "    print('rendering', s.name, flush=True)",
             "    reply(name=s.name, x=float(s.world_from_camera[0, 3]))",
             "print('engine done')"]
    engine.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logged = []
    session = EngineSession([sys.executable, str(engine)], log=logged.append)
    steps = list(demo_steps(seconds=1.0, fps=3.0))
    answers = [session.render(d) for d in steps]
    assert session.close() == 0
    assert [a["name"] for a in answers] == ["frame0000", "frame0001", "frame0002"]
    assert answers[0]["x"] < 0  # the camera behind the target
    assert "engine banner" in logged and "rendering frame0001" in logged
    assert json.dumps(answers)


FAKE_SERVER = '''
import json, sys, time
inp, out = sys.stdin.buffer, sys.stdout.buffer
out.write(json.dumps({"ready": True, "k_rgb": [1, 1, 1]}).encode() + b"\\n"); out.flush()
while True:
    line = inp.readline()
    if not line:
        break
    req = json.loads(line)
    payload = inp.read(req["payload"]) if req.get("payload") else None
    if req["op"] == "quit":
        out.write(b'{"ok": true}\\n'); out.flush(); break
    if req["op"] == "environment":
        time.sleep(0.2)  # a map takes a while
        out.write(json.dumps({"out": req["out"]}).encode() + b"\\n")
    else:  # compose: answer with the bytes reversed
        body = payload[::-1]
        rays = [req.get("scale"), req.get("supersample")]
        out.write(json.dumps({"white": len(payload), "rays": rays,
                              "payload": len(body)}).encode() + b"\\n")
        out.write(body)
    out.flush()
'''


def test_the_server_protocol_carries_bytes_and_answers_in_order(tmp_path):
    import time

    import numpy as np

    from orbital_worlds.client import EarthServer

    script = tmp_path / "fake_server.py"
    script.write_text(FAKE_SERVER, encoding="utf-8")
    server = EarthServer([sys.executable, str(script)])
    step = Step.from_dict(next(iter(demo_steps())))
    t0 = time.time()
    pending = server.environment_async(step.stage, step.utc, 64, tmp_path / "env0.hdr")
    assert time.time() - t0 < 0.15  # sent, not waited for
    rgba = np.arange(4 * 3 * 4, dtype=np.float32).reshape(4, 3, 4)
    answer = server.compose(np.eye(4), np.eye(3), 3, 4, step.stage, step.utc, rgba, [1, 1, 1],
                            out=tmp_path / "frame.png", scale=1.0, supersample=2)  # fmt: skip
    # the map's answer came first and was kept; the frame went as half floats, came back
    assert answer["white"] == rgba.size * 2
    assert answer["rays"] == [1.0, 2]  # the Earth's rays asked for
    back = np.frombuffer(answer["png"][::-1], np.float16).reshape(4, 3, 4)
    assert np.array_equal(back, rgba.astype(np.float16))
    assert (tmp_path / "frame.png").read_bytes() == answer["png"]
    assert pending.result() == str(tmp_path / "env0.hdr")
    server.close()


def test_the_earth_light_is_made_in_parallel_and_used_from_the_next_step(tmp_path):
    made, started = [], []

    class Pending:
        def __init__(self, out):
            self.out = out

        def result(self):
            return self.out

    def make(frame, utc, width, out):
        made.append(utc)

    def start(frame, utc, width, out):
        started.append(utc)
        return Pending(out)

    loop = EarthLightLoop(make, tmp_path, every=1.0, start=start)
    steps = [Step.from_dict(d, i) for i, d in enumerate(demo_steps(seconds=1.5, fps=4.0))]
    out = [loop.at(s) for s in steps]
    assert made == [steps[0].utc] and started == [steps[4].utc]  # the first made, then ahead
    assert [o[1] for o in out] == [True, False, False, False, False, True]
    assert out[5][0].name == "env00001.hdr" and out[4][0].name == "env00000.hdr"


def test_a_map_is_prepared_when_used_without_a_server_that_says_when_it_arrives(tmp_path):
    class Pending:
        def __init__(self, out):
            self.out = out

        def result(self):
            return self.out

    prepared = []

    def prepare(path, radiance):
        prepared.append(path.name)
        return path.name.upper()

    loop = EarthLightLoop(lambda *a: None, tmp_path, every=1.0,
                          start=lambda frame, utc, width, out: Pending(out), prepare=prepare)
    steps = [Step.from_dict(d, i) for i, d in enumerate(demo_steps(seconds=1.5, fps=4.0))]
    seen = []
    for s in steps:
        path, new = loop.at(s)
        if new:
            seen.append((s.name, loop.prepared))
    loop.close()
    assert seen == [("frame0000", "ENV00000.HDR"), ("frame0005", "ENV00001.HDR")]
    assert prepared == ["env00000.hdr", "env00001.hdr"]


def test_not_waiting_for_a_fit_keeps_the_map_before_until_it_is_done(tmp_path):
    import threading
    import time

    class Pending:  # a map whose answer has already arrived
        def __init__(self, out):
            self.out = out

        def result(self):
            return self.out

        def on_ready(self, fn):
            fn(self.out, None)

    release = {"env00001.hdr": threading.Event(), "env00002.hdr": threading.Event()}

    def prepare(path, radiance):
        if path.name in release:
            release[path.name].wait(5.0)  # a slow fit
        return path.name

    loop = EarthLightLoop(lambda *a: None, tmp_path, every=1.0, prepare=prepare, wait=False,
                          start=lambda frame, utc, width, out: Pending(out))  # fmt: skip
    steps = [Step.from_dict(d, i) for i, d in enumerate(demo_steps(seconds=2.5, fps=4.0))]
    for s in steps[:5]:  # frame0004 asks for the second map
        loop.at(s)
    t0 = time.perf_counter()
    path, new = loop.at(steps[5])  # its fit not done: the first map, no wait
    assert time.perf_counter() - t0 < 1.0
    assert (path.name, new, loop.prepared) == ("env00000.hdr", False, "env00000.hdr")
    release["env00001.hdr"].set()
    while not loop._preparing.done():
        time.sleep(0.01)
    path, new = loop.at(steps[6])  # done: used from here, one step later
    assert (path.name, new, loop.prepared) == ("env00001.hdr", True, "env00001.hdr")
    assert loop.at(steps[7]) == (path, False)
    # frame0008 asks for the third; frame0009 does not wait for it...
    assert loop.at(steps[8])[0].name == "env00001.hdr"
    assert loop.at(steps[9]) == (path, False)
    # ...but a step at which the next map is due does
    late = Step.from_dict(list(demo_steps(seconds=3.5, fps=4.0))[12], 12)
    threading.Timer(0.2, release["env00002.hdr"].set).start()
    path, new = loop.at(late)
    assert (path.name, new, loop.prepared) == ("env00002.hdr", True, "env00002.hdr")
    assert loop.pending is not None  # and asks for the next one
    loop.close()


@pytest.mark.parametrize("delay", [1, 3, 9])
def test_a_map_is_used_the_steps_asked_for_after_its_request(tmp_path, delay):
    # the same step whether its fit is done or not (it is waited for there), and at the latest
    # the step at which the next map is due
    import threading

    class Pending:  # a map whose answer has already arrived
        def __init__(self, out):
            self.out = out

        def result(self):
            return self.out

        def on_ready(self, fn):
            fn(self.out, None)

    steps = [Step.from_dict(d, i) for i, d in enumerate(demo_steps(seconds=3.5, fps=4.0))]
    seen = {}
    for slow in (False, True):
        gate = threading.Event()

        def prepare(path, radiance, gate=gate, slow=slow):
            if slow and path.name == "env00001.hdr":
                assert gate.wait(5.0)  # done only once its step waits for it
            return path.name

        loop = EarthLightLoop(lambda *a: None, tmp_path, every=1.0, prepare=prepare, delay=delay,
                              start=lambda frame, utc, width, out: Pending(out))  # fmt: skip
        seen[slow] = []
        for i, s in enumerate(steps):
            if i == 4 + min(delay, 4):
                threading.Timer(0.1, gate.set).start()
            path, new = loop.at(s)
            assert loop.prepared == path.name
            seen[slow].append((path.name, new))
        loop.close()
    assert seen[True] == seen[False]
    late = min(delay, 4)  # (every = 4 steps)
    assert [i for i, (_, new) in enumerate(seen[True]) if new] == [
        i for i in (0, 4 + late, 8 + late, 12 + late) if i < len(steps)]
    with pytest.raises(ValueError):
        EarthLightLoop(lambda *a: None, tmp_path, delay=0)


def test_asking_the_system_for_full_speed_never_fails():
    import sys

    from orbital_worlds._host import ask_full_speed

    assert ask_full_speed() is (sys.platform == "win32")


FAKE_MAP_SERVER = r'''
import json, sys, time
import numpy as np
inp, out = sys.stdin.buffer, sys.stdout.buffer
out.write(json.dumps({"ready": True, "k_rgb": [1, 1, 1], "protocol": 2}).encode() + b"\n")
out.flush()
while True:
    line = inp.readline()
    if not line:
        break
    req = json.loads(line)
    payload = inp.read(req["payload"]) if req.get("payload") else None
    if req["op"] == "quit":
        out.write(b'{"ok": true}\n'); out.flush(); break
    if req["op"] == "environment":
        w = req["width"]
        env = np.full((w // 2, w, 3), float(req["utc"][17:19]), np.float32)
        if req.get("reply") == "raw":
            out.write(json.dumps({"out": req["out"], "shape": list(env.shape),
                                  "dtype": "float32", "payload": env.nbytes}).encode() + b"\n")
            out.write(env.tobytes())
        else:
            out.write(json.dumps({"out": req["out"]}).encode() + b"\n")
    else:  # compose: slow, so the map's answer is read while waiting for it
        time.sleep(0.3)
        out.write(json.dumps({"white": 1.0}).encode() + b"\n")
    out.flush()
'''


def test_a_map_is_prepared_in_a_thread_as_soon_as_its_answer_arrives(tmp_path):
    import threading
    import time

    import numpy as np

    from orbital_worlds.client import EarthServer

    script = tmp_path / "fake_map_server.py"
    script.write_text(FAKE_MAP_SERVER, encoding="utf-8")
    for raw in (False, True):
        server = EarthServer([sys.executable, str(script)])
        log = []

        def prepare(path, radiance, log=log):
            log.append((path.name, None if radiance is None else float(radiance.mean()),
                        threading.current_thread() is threading.main_thread(), time.time()))
            return path.name

        loop = EarthLightLoop(server.environment, tmp_path / f"maps{raw}", every=1.0, width=8,
                              start=server.environment_async, prepare=prepare, raw=raw)
        steps = [Step.from_dict(d, i) for i, d in enumerate(demo_steps(seconds=1.5, fps=4.0))]
        for s in steps:
            loop.at(s)  # (frame0004 asks for a map: its answer comes while composing)
            if s.name == "frame0004":
                t0 = time.time()
                server.compose(np.eye(4), np.eye(3), 3, 4, s.stage, s.utc, None, [1, 1, 1],
                               bbox=(0, 0, 0, 0), reply="none")  # fmt: skip
                t1 = time.time()
                assert len(log) == 2 and log[1][3] < t1  # prepared before compose returned
            if s.name == "frame0005":
                assert loop.prepared == "env00001.hdr"
        loop.close()
        server.close()
        assert log[0][:3] == ("env00000.hdr", None, True)  # the first map: in the loop
        # the second: in the worker, with the map's floats when asked for and sent
        assert log[1][:3] == ("env00001.hdr", 1.0 if raw else None, False)
        assert t0 <= log[1][3]


def test_the_server_quality_is_passed_to_its_command_line_or_left_at_its_default():
    import pytest

    from orbital_worlds.client import EarthServer

    plain = EarthServer.wsl_command("py", "/g", repo="/r", tiles="/t")
    assert plain[-1] == "cd /r && PYTHONPATH=/r py -m orbital_worlds serve --globe /g --tiles /t"
    large = EarthServer.wsl_command("py", "/g", repo="/r", tiles="/t", tiled_px=7168)
    assert large[-1].endswith("--tiles /t --tiled-px 7168") and "--tiled-px" not in plain[-1]
    fast = EarthServer.wsl_command("py", "/g", repo="/r", quality="realtime")
    assert fast[-1].endswith("serve --globe /g --quality realtime")
    with pytest.raises(ValueError):
        EarthServer.wsl_command("py", "/g", repo="/r", quality="fast")
    with pytest.raises(ValueError):
        EarthServer.start("/g", quality="fast")


def test_the_long_form_of_a_windows_path_is_read_under_mnt_on_linux(monkeypatch):
    # Path.resolve on Windows can give \\?\C:\...: the server wrote such a file in its working
    # folder under that name, not where the client asked
    monkeypatch.setattr(sys, "platform", "linux")
    assert local_path("\\\\?\\C:\\Users\\me\\runs\\f.png") == "/mnt/c/Users/me/runs/f.png"
    assert local_path("\\\\?\\UNC\\host\\share\\f.png") == "\\\\?\\UNC\\host\\share\\f.png"
    monkeypatch.setattr(sys, "platform", "win32")
    assert local_path("\\\\?\\C:\\Users\\me") == "\\\\?\\C:\\Users\\me"


def test_the_server_handover_is_passed_to_its_command_line_or_left_at_its_default(monkeypatch):
    import pytest

    from orbital_worlds import cli, server
    from orbital_worlds.client import EarthServer

    plain = EarthServer.wsl_command("py", "/g", repo="/r", tiles="/t")
    single = EarthServer.wsl_command("py", "/g", repo="/r", tiles="/t", handover="single")
    assert single[-1] == plain[-1] + " --handover single" and "--handover" not in plain[-1]
    with pytest.raises(ValueError):
        EarthServer.wsl_command("py", "/g", repo="/r", handover="double")
    with pytest.raises(ValueError):
        EarthServer.start("/g", handover="double")
    started = []
    monkeypatch.setattr(EarthServer, "__init__",
                        lambda self, command, transport: started.append(command))  # fmt: skip
    EarthServer.start("/g", "py", tiles="/t", wsl=False, handover="single")
    EarthServer.start("/g", "py", tiles="/t", wsl=True, handover="single")
    EarthServer.start("/g", "py", tiles="/t", wsl=False)
    assert started[0][-2:] == ["--handover", "single"]
    assert started[1][-1].endswith("--tiles /t --handover single")
    assert "--handover" not in started[2]
    served = []
    serve = server.serve
    monkeypatch.setattr(server, "serve", lambda *args: served.append(args))
    cli.main(["serve", "--globe", "g", "--tiles", "t", "--handover", "single"])
    cli.main(["serve", "--globe", "g", "--tiles", "t"])
    assert [args[7] for args in served] == ["single", "prefetch"]

    class Built(Exception):
        pass

    def built(*args, **kwargs):
        raise Built(kwargs)

    import io
    import types

    pytest.importorskip("torch")  # (the server's renderer)
    try:
        import cv2  # noqa: F401
    except ImportError:  # (a Python without OpenCV: the renderer's module imported all the same)
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    import orbital_worlds.render as render

    monkeypatch.setattr(render, "EarthRenderer", built)
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO()))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO()))
    with pytest.raises(Built) as made:
        serve("/g", tiles="/t", handover="single")
    assert made.value.args[0]["handover"] == "single"


def test_the_server_reanchor_is_passed_to_its_command_line_or_left_at_its_default(monkeypatch):
    """--reanchor whole or spread from the client's start and wsl_command to `orbital-worlds
    serve`, after --reuse; not given, nothing (the server's default, spread); anything else
    refused before a server is started."""
    import pytest

    from orbital_worlds.client import EarthServer

    plain = EarthServer.wsl_command("py", "/g", repo="/r", reuse="world")
    for reanchor in ("whole", "spread"):
        given = EarthServer.wsl_command("py", "/g", repo="/r", reuse="world", reanchor=reanchor)
        assert given[-1] == plain[-1] + f" --reanchor {reanchor}"
    assert "--reanchor" not in plain[-1]
    with pytest.raises(ValueError):
        EarthServer.wsl_command("py", "/g", repo="/r", reanchor="half")
    started = []
    monkeypatch.setattr(EarthServer, "__init__",
                        lambda self, command, transport: started.append(command))  # fmt: skip
    with pytest.raises(ValueError):
        EarthServer.start("/g", "py", wsl=False, reanchor="half")
    EarthServer.start("/g", "py", tiles="/t", wsl=False, reuse="world", reanchor="whole")
    EarthServer.start("/g", "py", tiles="/t", wsl=True, reuse="world", reanchor="whole")
    EarthServer.start("/g", "py", tiles="/t", wsl=False, reuse="world")
    assert started[0][-4:] == ["--reuse", "world", "--reanchor", "whole"]
    assert started[1][-1].endswith("--tiles /t --reuse world --reanchor whole")
    assert "--reanchor" not in started[2] and len(started) == 3


def test_the_server_reuse_is_passed_to_its_command_line_or_left_at_its_default(monkeypatch):
    """--reuse world (and --reanchor) from the client's start and wsl_command to `orbital-worlds
    serve` and on to the renderer; none (the default) passes nothing; a server whose backend is
    PyTorch's serves without the reuse (said on its standard error), not an error."""
    import io
    import types

    import pytest

    from orbital_worlds import cli, server
    from orbital_worlds.client import EarthServer

    plain = EarthServer.wsl_command("py", "/g", repo="/r", tiles="/t")
    world = EarthServer.wsl_command("py", "/g", repo="/r", tiles="/t", reuse="world")
    assert world[-1] == plain[-1] + " --reuse world" and "--reuse" not in plain[-1]
    with pytest.raises(ValueError):
        EarthServer.wsl_command("py", "/g", repo="/r", reuse="screen")
    with pytest.raises(ValueError):
        EarthServer.start("/g", reuse="screen")
    started = []
    monkeypatch.setattr(EarthServer, "__init__",
                        lambda self, command, transport: started.append(command))  # fmt: skip
    EarthServer.start("/g", "py", tiles="/t", wsl=False, reuse="world")
    EarthServer.start("/g", "py", tiles="/t", wsl=True, reuse="world", handover="single")
    EarthServer.start("/g", "py", tiles="/t", wsl=False)
    assert started[0][-2:] == ["--reuse", "world"]
    assert started[1][-1].endswith("--tiles /t --handover single --reuse world")
    assert "--reuse" not in started[2]
    served = []
    serve = server.serve
    monkeypatch.setattr(server, "serve", lambda *args: served.append(args))
    cli.main(["serve", "--globe", "g", "--reuse", "world"])
    cli.main(["serve", "--globe", "g", "--reuse", "world", "--reanchor", "whole"])
    cli.main(["serve", "--globe", "g"])
    assert [args[8:] for args in served] == [("world", "spread"), ("world", "whole"),
                                             ("none", "spread")]  # fmt: skip

    pytest.importorskip("torch")  # (the server's renderer)
    try:
        import cv2  # noqa: F401
    except ImportError:  # (a Python without OpenCV: the renderer's module imported all the same)
        monkeypatch.setitem(sys.modules, "cv2", types.ModuleType("cv2"))
    import orbital_worlds.render as render

    class Renderer:
        def __init__(self, *args, **kwargs):
            self.kwargs, self.reused = kwargs, None
            self.backend = backend

        def _set_reuse(self, reuse, reanchor):
            self.reused = (reuse, reanchor)

    made = []

    class Ran(Exception):
        pass

    def session(renderer):
        made.append(renderer)
        raise Ran

    monkeypatch.setattr(render, "EarthRenderer", Renderer)
    monkeypatch.setattr(server, "Session", session)
    for backend, reuse, reused in (("warp", "world", ("world", "whole")), ("torch", "world", None),
                                   ("warp", "none", None)):  # fmt: skip
        err = io.StringIO()
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO()))
        monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO()))
        monkeypatch.setattr(sys, "stderr", err)
        with pytest.raises(Ran):
            serve("/g", reuse=reuse, reanchor="whole")
        assert made[-1].reused == reused
        assert "reuse" not in made[-1].kwargs and made[-1].kwargs["reanchor"] == "whole"
        assert ("no reuse world without the warp backend" in err.getvalue()) == (
            backend == "torch")
