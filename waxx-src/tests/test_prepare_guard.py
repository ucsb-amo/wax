"""waxx.util.device_state.prepare_guard: a warm process is kept off the lab until
GO.  Every address is on TEST-NET-1 (192.0.2.0/24, never routed) and every
refusal must come BEFORE the act, so nothing is ever sent."""
import os
import shutil
import socket
import subprocess
import sys

import pytest

from waxx.util.device_state import prepare_guard as pg, queue_gate as qg

NOWHERE = ("192.0.2.1", 9)


@pytest.fixture
def armed(tmp_path):
    folder = os.path.normcase(str(tmp_path / "queue"))
    os.makedirs(folder)
    pg.arm(lambda p: p.startswith(folder), lambda p: p.startswith("\\\\"))
    yield tmp_path / "queue"
    pg.disarm()


def refused(act):
    with pytest.raises(SystemExit) as e:
        act()
    assert e.value.code == pg.EXIT_WARM_UNSAFE and pg.why()


def test_a_connection_and_a_datagram_are_refused(armed):
    with socket.socket() as s:
        refused(lambda: s.connect(NOWHERE))
    with socket.socket(type=socket.SOCK_DGRAM) as s:
        refused(lambda: s.sendto(b"x", NOWHERE))


def test_sending_on_an_open_connection_is_refused(armed):
    a, b = socket.socketpair()                        # itself allowed: a local pipe
    with a, b:
        refused(lambda: a.sendall(b"OUTP ON"))
        refused(lambda: a.send(b"OUTP ON"))
        b.setblocking(False)
        with pytest.raises(BlockingIOError):
            b.recv(1)                                 # nothing arrived


def test_zmq_and_serial_are_refused(armed):
    zmq, serial = pytest.importorskip("zmq"), pytest.importorskip("serial")
    ctx = zmq.Context()
    s = ctx.socket(zmq.REQ)
    refused(lambda: s.connect("tcp://192.0.2.1:9"))
    s.close(0)
    ctx.term()
    refused(lambda: serial.Serial("COM250"))


def test_programs_and_shared_files_are_refused(armed):
    refused(lambda: subprocess.run([sys.executable, "-c", "pass"]))
    target = armed / "state.json"
    refused(lambda: open(target, "w"))
    assert not target.exists()
    refused(lambda: os.listdir("\\\\192.0.2.1\\share"))


@pytest.mark.parametrize("act", [
    lambda a, b: os.replace(a, b), lambda a, b: os.rename(a, b), lambda a, b: shutil.copy(a, b),
    lambda a, b: shutil.copy2(a, b), lambda a, b: shutil.copyfile(a, b),
    lambda a, b: shutil.move(a, b), lambda a, b: os.mkdir(b), lambda a, b: os.link(a, b),
], ids=["replace", "rename", "copy", "copy2", "copyfile", "move", "mkdir", "link"])
def test_a_file_put_into_a_guarded_folder_is_refused(armed, tmp_path, act):
    source, target = tmp_path / "mine.txt", armed / "state.json"
    source.write_text("x")
    refused(lambda: act(str(source), str(target)))
    assert source.exists() and not target.exists()


def test_the_same_file_moves_are_allowed_outside_it(armed, tmp_path):
    source = tmp_path / "mine.txt"
    source.write_text("x")
    shutil.copy2(source, tmp_path / "b.txt")
    os.replace(tmp_path / "b.txt", tmp_path / "c.txt")
    pg.check()
    assert (tmp_path / "c.txt").exists()


def test_reading_and_own_temp_files_are_allowed(armed, tmp_path):
    with open(__file__) as f:
        f.read(1)
    (tmp_path / "scratch.txt").write_text("ok")
    pg.check()


def test_trusted_code_may_use_the_network(armed):
    @pg.trusted
    def framework():
        a, b = socket.socketpair()
        with a, b:
            a.sendall(b"hi")
            return b.recv(2)
    assert framework() == b"hi"
    pg.check()


def test_a_swallowed_refusal_never_gets_go(armed, monkeypatch):
    with socket.socket() as s:
        try:
            s.connect(NOWHERE)
        except BaseException:                         # noqa: BLE001  (as a bare except would)
            pass

    class NeverAsked:
        def request(self, *a, **k):
            raise AssertionError("ready was sent")
    monkeypatch.setenv(qg.WARM_ENV, "0123456789abcdef")
    monkeypatch.setenv(qg.JOB_ENV, "7:abc123")
    for key, value in (("read", False), ("go", None), ("hello", True), ("ready_sent", False),
                       ("transport", NeverAsked())):
        monkeypatch.setitem(qg._state, key, value)
    monkeypatch.setitem(qg._state, "token", None)
    refused(qg.ensure_go)


def test_disarm_restores_everything(armed):
    pg.disarm()
    assert "send" not in vars(socket.socket)
    a, b = socket.socketpair()
    with a, b:
        a.sendall(b"hi")
        assert b.recv(2) == b"hi"
    pg.check()


CHILD = r"""
import sys
sys.path[:0] = {path!r}
import waxx
from waxx.util.device_state import prepare_guard as pg
import waxx.base.expt
import waxx.util.artiq.core
assert pg._state["armed"] and not pg.why(), pg.why()
import socket
try:
    socket.create_connection(("192.0.2.1", 9), timeout=1)
finally:
    print("NOT REACHED BY A SEND")
"""


def test_a_warm_process_is_guarded_from_its_first_waxx_import():
    env = dict(os.environ, **{qg.WARM_ENV: "0123456789abcdef"})
    r = subprocess.run([sys.executable, "-c", CHILD.format(path=sys.path)], env=env,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == pg.EXIT_WARM_UNSAFE, r.stdout + r.stderr
    assert "stopped before GO" in r.stdout


def run_armed(tmp_path, body):
    """``body`` in a process of its own with the guard armed."""
    script = tmp_path / "armed.py"
    script.write_text(
        "import sys\n"
        "from waxx.util.device_state import prepare_guard as pg\n"
        "import multiprocessing, os, subprocess\n"
        "def child():\n    pass\n"
        "if __name__ == '__main__':\n"
        "    pg.arm(lambda p: False, lambda p: False)\n" + body)
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if p))
    return subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True,
                          timeout=60)


def test_a_plain_import_of_spcm_passes(tmp_path):
    pytest.importorskip("spcm")
    r = run_armed(tmp_path, "    import spcm\n    pg.check()\n    print('passed', spcm.__version__)\n")
    assert r.returncode == 0 and "passed" in r.stdout, r.stdout + r.stderr


@pytest.mark.parametrize("act", [
    "subprocess.run(['git', 'rev-parse', 'HEAD'])",       # git, but not spcm's
    "import spcm; spcm._version.get_versions()",          # spcm's, but not while importing
    "import spcm; subprocess.run([sys.executable, '-c', 'pass'])",
    "multiprocessing.get_context('spawn').Process(target=child).start()",
    "os.spawnv(os.P_WAIT, sys.executable, [sys.executable, '-c', 'pass'])",
    "os.system('exit 0')",
])
def test_every_other_program_start_is_refused(tmp_path, act):
    if "spcm" in act:
        pytest.importorskip("spcm")
    r = run_armed(tmp_path, f"    {act}\n    print('NOT REFUSED')\n")
    assert r.returncode == pg.EXIT_WARM_UNSAFE, r.stdout + r.stderr
    assert "started a program" in r.stdout and "NOT REFUSED" not in r.stdout


def test_opening_a_visa_resource_in_prepare_makes_a_job_cold(tmp_path):
    from waxx.util.device_state.job_source import cold_reason
    f = tmp_path / "expt.py"
    for call in ("pyvisa.ResourceManager()", "rm.open_resource('x')"):
        f.write_text(f"class E:\n    def prepare(self):\n        {call}\n")
        assert "touches the lab before GO" in cold_reason(f)


def test_a_process_that_is_not_warm_is_untouched():
    env = {k: v for k, v in os.environ.items() if k != qg.WARM_ENV}
    code = ("import sys; sys.path[:0] = %r\nimport waxx.util.device_state.queue_gate\n"
            "from waxx.util.device_state import prepare_guard as pg\n"
            "assert not pg._state['armed'] and not pg._state['hook'] and not pg._undo" % sys.path)
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True,
                       timeout=60)
    assert r.returncode == 0, r.stderr


def test_asking_liveod_for_the_block_order_is_allowed_before_go(armed):
    """The default shuffle asks liveOD in finish_prepare, which a warm process runs before GO."""
    from types import SimpleNamespace
    from waxx.base.expt import Expt
    a, b = socket.socketpair()
    with a, b:
        def poll():
            a.sendall(b"POLL")                        # what the guard refuses anyone else
            return {"features": {"shot_order": True}}
        refused(poll)
        pg.disarm()
        pg.arm(lambda p: False, lambda p: False)
        Expt._check_liveod_takes_shot_order(SimpleNamespace(
            shot_order=[0], run_info=SimpleNamespace(save_data=1), live_od_client=SimpleNamespace(poll=poll)))
        assert b.recv(4) == b"POLL" and not pg.why()


@pytest.mark.skipif(sys.platform != "win32", reason="the detached launcher is Windows only")
def test_a_warm_command_starts_and_is_itself_guarded(tmp_path):
    """The real detached launcher with the warm variable set: it starts the command
    (2026-12-24: the guard stopped the launcher itself), and the command is armed."""
    import time
    from waxx.util.device_state import detached
    code = tmp_path / "child.py"
    code.write_text("from waxx.util.device_state import prepare_guard as g, queue_gate\n"
                    "print('ARMED', g._state['armed'], flush=True)\n"
                    "import subprocess, sys\nsubprocess.run([sys.executable, '-c', 'pass'])\n"
                    "print('NOT STOPPED', flush=True)\n", encoding="utf-8")
    log = tmp_path / "job.out"
    watch = detached.launch(f'"{sys.executable}" "{code}"', cwd=str(tmp_path), log_path=str(log),
                            env={**os.environ, qg.WARM_ENV: "test-token"}, below_normal=True)
    end = time.monotonic() + 60
    while watch.poll() is None and time.monotonic() < end:
        time.sleep(0.1)
    text = log.read_text(encoding="utf-8", errors="replace")
    assert "ARMED True" in text and "NOT STOPPED" not in text and "stopped before GO" in text
    assert watch.poll() == pg.EXIT_WARM_UNSAFE


def test_listing_the_cameras_is_allowed_before_go_and_nothing_else_of_beacon(armed):
    """finish_prepare lists the diagnostic cameras from worker threads (HELLO, LIST_CAMERAS)."""
    zmq = pytest.importorskip("zmq")
    directory = pytest.importorskip("beacon.camera.directory")
    d = directory.CameraDirectory(request_timeout_s=0.05)
    try:
        d._query_server("127.0.0.1", 9, ("nobody",))                         # nobody listens: times out
    except zmq.ZMQError:
        pass
    assert not pg.why()
    refused(lambda: d._socket("127.0.0.1", 9))
    d._ctx.destroy(linger=0)                                                 # the refused socket was never closed
