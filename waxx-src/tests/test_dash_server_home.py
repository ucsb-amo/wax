"""A server that belongs to another PC is watched, never started here: the
supervisor, the panel header, the Running Servers row and the Servers menu.
Offscreen Qt; no process is started (_spawn fails the test) and no beacon heard."""
import os
import types

import pytest
from PyQt6.QtWidgets import QApplication

from waxx.util.dashboard import dashboard_window as dw
from waxx.util.dashboard import host_config, theme
from waxx.util.dashboard import server_supervisor as sv
from waxx.util.dashboard.panel_header import PanelHeaderBar
from waxx.util.dashboard.running_servers_panel import RunningServersPanel
from waxx.util.dashboard.server_supervisor import ServerSupervisor, SupervisorState as S


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def heard(monkeypatch):
    """The ids whose beacon is on the (simulated) network."""
    ids = set()
    monkeypatch.setattr(sv, "_beacon_seen", lambda sid, heard_after=None: sid in ids)
    return ids


@pytest.fixture
def spawned(monkeypatch):
    calls = []
    monkeypatch.setattr(ServerSupervisor, "_spawn", lambda self: calls.append(self.server_id))
    return calls


def _sup(home=""):
    return ServerSupervisor("als", ["never-run"], beacon_id="als_laser",
                            requires_data_dir=False, home_pc=home)


def test_another_pcs_server_is_never_started_here(qapp, heard, spawned):
    sup = _sup("kong")
    sup.start()
    sup.reset_and_start()
    sup.restart()
    assert spawned == [] and sup.state == S.IDLE
    here = _sup()
    here.start()
    assert spawned == ["als"]


def test_it_is_seen_coming_up_and_going_down_on_its_own_pc(qapp, heard, spawned):
    sup = _sup("kong")
    assert sup._external_timer.isActive()
    for _ in range(2):                          # and again after it went down once
        heard.add("als_laser")
        sup._recheck_external()
        assert sup.state == S.EXTERNAL and sup._external_timer.isActive()
        heard.clear()
        sup._recheck_external()
        assert sup.state == S.IDLE and sup._external_timer.isActive()
    assert spawned == []


def test_a_server_of_this_pc_is_not_polled_while_idle(qapp, heard):
    sup = _sup()
    assert not sup._external_timer.isActive()
    heard.add("als_laser")
    assert sup.check_external() and sup._external_timer.isActive()
    heard.clear()
    sup._recheck_external()
    assert sup.state == S.IDLE and not sup._external_timer.isActive()


def test_the_header_says_where_it_runs_and_offers_nothing(qapp):
    header = PanelHeaderBar("ALS")
    header.set_home_pc("kong")
    assert header._pill.menu_.actions()[0].text() == "Runs on kong: start or stop it there"
    for state, tip in ((S.IDLE, "Not running on kong, or this PC cannot hear it"),
                       (S.EXTERNAL, "Running on kong")):
        header.set_state(state)
        assert header._pill.toolTip() == tip
        assert not any(b.isEnabled() for b in (header._start_btn, header._stop_btn,
                                               header._restart_btn))
    header.set_state(S.RUNNING)                 # one left over from before, on this PC
    assert header._stop_btn.isEnabled() and not header._restart_btn.isEnabled()


def test_the_running_servers_row(qapp, heard):
    sup = _sup("kong")
    panel = RunningServersPanel([("als", "ALS", sup)])
    row = panel._rows["als"]
    assert row.state.text() == "off (kong)"
    heard.add("als_laser")
    sup._recheck_external()
    assert row.state.text() == "on kong" and theme.OK in row.led.styleSheet()
    assert not row.toggle.isEnabled() and not row.restart.isEnabled()


def test_the_servers_menu(qapp, heard):
    win = dw.DashboardMainWindow("server", "Test dashboard", [], host_ip="test")
    try:
        win.register_supervisors({"als": _sup("kong"), "tpi": _sup()}, labels={})
        win._rebuild_servers_menu()
        subs = {a.menu().title().split("  ")[1]: a.menu() for a in win._servers_menu.actions()
                if a.menu() is not None}
        enabled = {sid: [a.text() for a in m.actions() if a.isEnabled()] for sid, m in subs.items()}
        assert enabled == {"als": [], "tpi": ["Start", "Restart"]}
        assert subs["als"].title().endswith("off (kong)")
    finally:
        win.deleteLater()


def test_which_pc_is_home(monkeypatch):
    table = types.SimpleNamespace(SERVER_HOME={"als": "10.0.0.1"}, PC_NAMES={"10.0.0.1": "kong"})
    monkeypatch.setattr(host_config, "_HOSTS_MODULE", "some.module")
    monkeypatch.setattr(host_config.importlib, "import_module", lambda name: table)
    home = host_config.load_server_home
    assert home("als", "10.0.0.1") == "" and home("als", "10.0.0.2") == "kong"
    assert home("tpi", "10.0.0.2") == ""                       # any PC may run it
    # the lab address is not known (a network fault): the hostname decides
    monkeypatch.setattr(host_config, "hostname", lambda: "KONG")
    assert home("als", None) == "" and home("als", "10.0.0.2") == "kong"
    monkeypatch.setattr(host_config, "hostname", lambda: "office")
    assert home("als", None) == "kong"
