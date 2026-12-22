"""Dashboard: a panel whose body raises an alert flashes its header and its tab
red, also while it is behind another tab, until the alert is over.
Offscreen Qt; QSettings is redirected to an INI file in tmp_path (never the registry)."""
import os
import time

import pytest
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtGui import QColor
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

from waxx.util.dashboard import dashboard_window as dw
from waxx.util.dashboard import theme
from waxx.util.dashboard.embed_helpers import WidgetPanelBase
from waxx.util.dashboard.panel_container import ClientPanel


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


def _pump(qapp, cond, timeout=5.0):
    t0 = time.monotonic()
    while not cond() and time.monotonic() - t0 < timeout:
        qapp.processEvents()
        time.sleep(0.01)
    return cond()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    path = str(tmp_path / "dash.ini")
    real = QSettings
    monkeypatch.setattr(dw, "QSettings", lambda *_a, **_k: real(path, real.Format.IniFormat))
    monkeypatch.setattr(dw.DashboardMainWindow, "_probe_data_dir", lambda self: None)
    panels = [
        dw.PanelPlacement(ClientPanel(pid, pid.upper(), WidgetPanelBase), area="right",
                          placement=place, tab_group="g", realize_eagerly=True)
        for pid, place in (("alone", "dock"), ("relay", "tab"), ("other", "tab"))
    ]
    w = dw.DashboardMainWindow("client", "Test dashboard", panels, host_ip="test")
    w.resize(900, 600)
    w.show()
    assert _pump(qapp, lambda: w._layout_ready)
    w._by_id["other"].raise_()                     # "relay" is behind it
    qapp.processEvents()
    w._alerts._timer.setInterval(10_000_000)       # the test steps the flashing itself
    yield w
    for pid in list(w._popped):
        w.return_panel(w._by_id[pid])
    w._layout_ready = False
    w.hide()
    w.deleteLater()


def _tab_colour(win, pid) -> str:
    bar, i = win._alerts._tab_of(win._by_id[pid])
    r = bar.tabRect(i)
    return bar.grab().toImage().pixelColor(r.left() + 3, r.center().y()).name()


def _header_colour(win, pid) -> str:
    hdr = win._by_id[pid].header()
    return hdr.grab().toImage().pixelColor(hdr.width() // 2, hdr.height() - 4).name()


RED = QColor(theme.ALERT).name()


def test_a_hidden_tab_flashes_until_the_alert_is_over(qapp, win):
    relay = win._by_id["relay"]
    assert win._alerts._tab_of(relay) and relay.visibleRegion().isEmpty()
    assert _tab_colour(win, "relay") != RED and not win._alerts._timer.isActive()

    relay.body_widget().set_alert("inhibited")
    assert win._alerts._timer.isActive()
    assert _tab_colour(win, "relay") == RED and _tab_colour(win, "other") != RED
    assert relay.header()._title.toolTip() == "inhibited"
    win._alerts._tick()
    assert _tab_colour(win, "relay") != RED
    win._alerts._tick()
    assert _tab_colour(win, "relay") == RED

    relay.body_widget().set_alert("")
    assert _tab_colour(win, "relay") != RED and not win._alerts._timer.isActive()


def test_the_red_tab_can_be_clicked(qapp, win):
    relay = win._by_id["relay"]
    relay.body_widget().set_alert("inhibited")
    bar, i = win._alerts._tab_of(relay)
    pos = bar.mapTo(win, bar.tabRect(i).center())
    QTest.mouseClick(win.windowHandle(), Qt.MouseButton.LeftButton,
                     Qt.KeyboardModifier.NoModifier, pos)
    assert _pump(qapp, lambda: not relay.visibleRegion().isEmpty())


def test_a_panel_with_no_tab_flashes_its_header(qapp, win):
    alone = win._by_id["alone"]
    alone.body_widget().set_alert("tripped")
    assert _header_colour(win, "alone") == RED
    win._alerts._tick()
    assert _header_colour(win, "alone") != RED


def test_unstacking_and_popping_out_keep_the_header_flashing(qapp, win):
    relay = win._by_id["relay"]
    relay.body_widget().set_alert("inhibited")
    win.pop_out(relay)
    qapp.processEvents()
    for _ in range(2):
        win._alerts._tick()
    assert _header_colour(win, "relay") == RED
    win.return_panel(relay)
    qapp.processEvents()
    for _ in range(2):
        win._alerts._tick()
    assert _header_colour(win, "relay") == RED
