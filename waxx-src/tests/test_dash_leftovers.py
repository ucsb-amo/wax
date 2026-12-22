"""A process left running by a dashboard that died is taken back by the next one.

Real processes, all dummies made here: a small script stands in for the
dashboard (it runs one ServerSupervisor) and another for what it supervises.
Nothing of the lab's is started, nothing goes on the network, and the records
live in tmp_path."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
import time

import pytest
from PyQt6.QtCore import QProcess
from PyQt6.QtWidgets import QApplication

from waxx.util.dashboard import server_records as rec
from waxx.util.dashboard import server_supervisor as sv
from waxx.util.dashboard.server_supervisor import ServerSupervisor, SupervisorState as S
from waxx.util.device_state.detached import kill_tree, process_started

pytestmark = pytest.mark.skipif(sys.platform != "win32", reason="Windows processes")

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

DUMMY = textwrap.dedent("""
    import logging, pathlib, sys, threading, time
    out = pathlib.Path(sys.argv[1]); mode = sys.argv[2]
    logging.basicConfig(level=logging.INFO)
    done = threading.Event()
    if mode == "polite":
        from beacon.supervised import attach
        attach(done.set)
    (out / "up").write_text("up")
    n = 0
    while not done.wait(0.05):
        n += 1
        print("tick", n, flush=(mode == "polite"))     # its reader may be gone
        logging.info("tick %d", n)
        if (out / "exit").exists():
            sys.exit(int((out / "exit").read_text()))
    (out / "clean").write_text("clean")
""")

FAKE_DASHBOARD = textwrap.dedent("""
    import json, sys
    from PyQt6.QtCore import QCoreApplication
    from waxx.util.dashboard.server_supervisor import ServerSupervisor
    app = QCoreApplication([])
    kw = json.loads(sys.argv[1])
    sup = ServerSupervisor(**kw)
    sup.start()
    app.exec()
""")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def no_beacons(monkeypatch):
    monkeypatch.setattr(sv, "_beacon_seen", lambda *a, **k: False)


def _until(cond, qapp=None, timeout=20.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if qapp is not None:
            qapp.processEvents()
        if cond():
            return True
        time.sleep(0.02)
    return False


@pytest.fixture
def lab(tmp_path, qapp):
    """``lab.kw(mode)``: supervisor arguments for the dummy; ``lab.crash(mode)``:
    a dashboard started it, then was killed; -> the dummy's record."""
    (tmp_path / "dummy.py").write_text(DUMMY)
    (tmp_path / "dash.py").write_text(FAKE_DASHBOARD)

    class Lab:
        path = tmp_path
        records = tmp_path / "records"
        dashboards, sups, pids = [], [], []

        def kw(self, mode="polite", **extra):
            return dict(server_id="dummy",
                        cmd=[sys.executable, str(tmp_path / "dummy.py"), str(tmp_path), mode],
                        requires_data_dir=False, record_dir=str(self.records),
                        stop_event=(mode == "polite"), log_path=str(tmp_path / "own.log"),
                        graceful_stop_timeout_s=5.0 if mode == "polite" else 0.3, **extra)

        def sup(self, mode="polite", **extra):
            s = ServerSupervisor(**self.kw(mode, **extra))
            self.sups.append(s)
            return s

        def dashboard(self, mode="polite"):
            p = subprocess.Popen([sys.executable, str(tmp_path / "dash.py"),
                                  json.dumps(self.kw(mode))], creationflags=_NO_WINDOW)
            self.dashboards.append(p)
            assert _until(lambda: (tmp_path / "up").exists()
                          and rec.read(self.records, "dummy") is not None)
            r = rec.read(self.records, "dummy")
            self.pids.append((r.pid, r.started))
            return p, r

        def crash(self, mode="polite"):
            p, r = self.dashboard(mode)
            p.kill()
            p.wait(10)
            assert _until(lambda: not r.owner_alive())
            time.sleep(0.3)                                # it ticks on, into a dead pipe
            assert process_started(r.pid) == r.started     # the leftover is still there
            return r

    lab = Lab()
    lab.dashboards, lab.sups, lab.pids = [], [], []
    yield lab
    for p in lab.dashboards:
        if p.poll() is None:
            p.kill()
    for s in lab.sups:
        s.suppress_restart()
        if s.is_alive():
            s.force_kill(wait_ms=2000)
        s.deleteLater()
    for pid, started in lab.pids:                          # only what was started here
        kill_tree(pid, started)
    qapp.processEvents()


def test_a_leftover_is_taken_back_then_stops_cleanly(lab, qapp):
    old = lab.crash()
    sup = lab.sup()
    lines = []
    sup.log_line.connect(lines.append)
    sup.start()
    assert sup.state == S.RUNNING and sup.pid() == old.pid    # no second copy
    assert sup._proc is None
    assert any("taken back" in x for x in lines)
    now = rec.read(lab.records, "dummy")
    assert now.owner_is_this_process() and now.pid == old.pid

    size = (lab.path / "own.log").stat().st_size
    assert _until(lambda: (lab.path / "own.log").stat().st_size > size)   # logging goes on

    sup.stop()
    assert sup.state == S.STOPPING
    assert _until(lambda: sup.state == S.IDLE, qapp)
    assert (lab.path / "clean").exists()                      # it closed itself
    assert not sup.is_alive() and rec.read(lab.records, "dummy") is None


def test_restart_of_a_leftover_gives_a_new_process(lab, qapp):
    old = lab.crash()
    sup = lab.sup()
    assert sup.take_back()
    sup.restart()
    assert _until(lambda: sup.state == S.RUNNING, qapp)
    assert sup._adopted is None and sup.pid() != old.pid
    assert rec.read(lab.records, "dummy").pid == sup.pid()


def test_one_without_a_stop_event_is_killed(lab, qapp):
    lab.crash("rude")
    sup = lab.sup("rude")
    assert sup.take_back()
    sup.stop()
    assert _until(lambda: sup.state == S.IDLE, qapp)
    assert not (lab.path / "clean").exists() and not sup.is_alive()


def test_closing_the_dashboard_stops_a_leftover_too(lab, qapp):
    lab.crash()
    sup = lab.sup()
    assert sup.take_back()
    assert sv.shutdown_all([sup], grace_ms=5000) == []         # nothing had to be killed
    assert (lab.path / "clean").exists() and not sup.is_alive()


def test_the_exit_of_a_leftover_is_noticed_and_is_a_crash(lab, qapp):
    lab.crash()
    sup = lab.sup()
    crashes = []
    sup.crashed.connect(crashes.append)
    assert sup.take_back()
    (lab.path / "exit").write_text("7")
    assert _until(lambda: sup.state == S.CRASHED, qapp)
    assert crashes == [7] and rec.read(lab.records, "dummy") is None


def test_one_of_a_living_dashboard_is_left_alone(lab, qapp):
    p, r = lab.dashboard()
    sup = lab.sup()
    assert not sup.take_back()
    sup.start()
    assert sup.state == S.EXTERNAL and not sup.is_alive()
    assert rec.read(lab.records, "dummy") == r                 # its record is untouched
    p.kill()
    p.wait(10)
    assert _until(lambda: not r.owner_alive())
    sup.start()                                                # Start on the EXTERNAL panel
    assert sup.state == S.RUNNING and sup.pid() == r.pid


def test_a_reused_pid_is_refused(lab, qapp, monkeypatch):
    """The record names a live pid (this test's own) with another creation time."""
    r = rec.new_record("dummy", os.getpid())
    r.started -= 100.0
    r.owner_pid, r.owner_started = 4, 1.0                      # not that dashboard
    rec.write(lab.records, r)
    monkeypatch.setattr(sv, "_kill_pid_tree", lambda pid: pytest.fail(f"killed {pid}"))
    sup = lab.sup()
    assert not sup.take_back() and not sup.is_alive()
    assert rec.read(lab.records, "dummy") is None              # a stale record goes


def test_a_normal_run_leaves_no_record(lab, qapp):
    sup = lab.sup()
    sup.start()
    assert _until(lambda: (lab.path / "up").exists(), qapp)
    assert rec.read(lab.records, "dummy").owner_is_this_process()
    assert not sup.take_back()                                 # it is already ours
    sup.stop()
    assert _until(lambda: sup.state == S.IDLE, qapp)
    assert (lab.path / "clean").exists() and rec.read(lab.records, "dummy") is None


def test_a_damaged_record_is_no_record(lab):
    lab.records.mkdir()
    (lab.records / "dummy.json").write_text("{not json")
    assert rec.read(lab.records, "dummy") is None
    assert not lab.sup().take_back()


def test_without_a_record_dir_nothing_is_written(qapp, monkeypatch):
    monkeypatch.setattr(QProcess, "start", lambda self, *a, **k: None)
    monkeypatch.setattr(rec, "write", lambda *a: pytest.fail("wrote a record"))
    sup = ServerSupervisor("dummy", ["never-launched.exe"], requires_data_dir=False)
    sup.start()
    sup._on_started()
    assert sup.state == S.RUNNING and sup.shutdown_request is None
    sup.deleteLater()
