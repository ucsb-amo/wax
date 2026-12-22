"""Autostart waits for the startup layout restore, and a layout dropped after a
crash takes its crash marker with it.  Offscreen Qt, QSettings in tmp_path, a
stand-in for the supervisor: nothing is launched."""
import os
import time

import pytest
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication, QLabel

from waxx.util.dashboard import dashboard_window as dw
from waxx.util.dashboard.panel_container import ClientPanel


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def ini(tmp_path, monkeypatch):
    path = str(tmp_path / "dash.ini")
    real = QSettings
    monkeypatch.setattr(dw, "QSettings", lambda *_a, **_k: real(path, real.Format.IniFormat))
    monkeypatch.setattr(dw.DashboardMainWindow, "_probe_data_dir", lambda self: None)
    return path


class Sup:
    """Records what the window asks of a supervisor, and when."""
    def __init__(self, events):
        self.events = events

    def take_back(self):
        self.events.append("take_back")
        return False

    def start(self):
        self.events.append("start")


def _pump(qapp, cond, rounds=500):
    for _ in range(rounds):
        qapp.processEvents()
        if cond():
            return True
        time.sleep(0.01)
    return False


def _window():
    panels = [dw.PanelPlacement(ClientPanel(p, p.upper(), lambda p=p: QLabel(p)), area="right")
              for p in ("alpha", "beta")]
    win = dw.DashboardMainWindow("client", "Test dashboard", panels, host_ip="test")
    win.resize(900, 600)
    return win


def _close(win):
    win._layout_ready = False
    win.hide()
    win.deleteLater()


@pytest.mark.parametrize("restore_fails", [False, True])
def test_autostart_waits_for_the_layout(qapp, ini, monkeypatch, restore_fails):
    events = []
    real = dw.DashboardMainWindow._restore_popped_panels

    def restore(self):
        events.append("restore")
        if restore_fails:
            self._layout_ready = True
            events.append("failed")
            return
        real(self)
    monkeypatch.setattr(dw.DashboardMainWindow, "_restore_popped_panels", restore)
    monkeypatch.setattr(dw.DashboardMainWindow, "AUTOSTART_SETTLE_MS", 20)
    win = _window()
    try:
        win._supervisors = {"one": Sup(events)}
        win._autostart_ids = ["one"]
        win.schedule_autostart(delay_ms=0)         # due long before the layout is up
        win.show()
        assert _pump(qapp, lambda: "start" in events)
        order = [e for e in events if e != "failed"]
        assert order == ["restore", "take_back", "start"]
    finally:
        _close(win)


def test_autostart_after_the_layout_starts_at_once(qapp, ini):
    events = []
    win = _window()
    try:
        win.show()
        assert _pump(qapp, lambda: win._layout_ready)
        win._supervisors = {"one": Sup(events)}
        win._autostart_ids = []                    # not in the autostart set
        win.schedule_autostart(delay_ms=0)
        assert _pump(qapp, lambda: events)
        assert events == ["take_back"]             # taken back all the same, not started
    finally:
        _close(win)


def test_the_crash_marker_goes_with_the_layout_it_belongs_to(qapp, ini):
    win = _window()
    key = win._layout_key("restore_pending")
    _close(win)
    store = QSettings(ini, QSettings.Format.IniFormat)
    store.setValue(key, True)                      # the last launch died in restoreState
    store.sync()

    win = _window()
    try:
        assert QSettings(ini, QSettings.Format.IniFormat).value(key) is None
        win.show()
        assert _pump(qapp, lambda: win._layout_ready)
        win.panel("beta").hide()
        win._save_layout()
    finally:
        _close(win)

    win = _window()                                # and the next one keeps its layout
    try:
        win.show()
        assert _pump(qapp, lambda: win._layout_ready)
        assert win.panel("beta").isHidden()
    finally:
        _close(win)
