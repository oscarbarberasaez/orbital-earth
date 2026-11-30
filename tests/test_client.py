import json
import sys
from datetime import timedelta

from orbital_earth.client import EarthLightLoop, EngineSession
from orbital_earth.server import local_path
from orbital_earth.steps import Step, demo_steps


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
             "from orbital_earth.steps import read_steps, reply",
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

    from orbital_earth.client import EarthServer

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
