"""Dashboard layouts: working layout autosave + named layouts from the toolbar dropdown.
Offscreen Qt; QSettings is redirected to an INI file in tmp_path (never the registry)."""
import os
import time

import pytest
from PyQt6.QtCore import QObject, QRect, QSettings, QSize, pyqtSignal
from PyQt6.QtWidgets import QApplication, QInputDialog, QLabel, QMessageBox

from waxx.util.dashboard import dashboard_window as dw
from waxx.util.dashboard.layout_store import DEFAULT_NAME, UNSAVED_LABEL, LayoutSnapshot, LayoutStore
from waxx.util.dashboard.log_panel import LogPanel
from waxx.util.dashboard.panel_container import ClientPanel, ServerPanel
from waxx.util.dashboard.server_supervisor import SupervisorState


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


def _pump(qapp, cond=lambda: False, rounds=300):
    """Run the event loop (timers included) until *cond* holds, ~10 ms per round."""
    for _ in range(rounds):
        qapp.processEvents()
        if cond():
            return
        time.sleep(0.01)


def _make_window(qapp):
    panels = [
        dw.PanelPlacement(ClientPanel(pid, pid.upper(), lambda pid=pid: QLabel(pid)), area="right")
        for pid in ("alpha", "beta", "gamma")
    ]
    win = dw.DashboardMainWindow("client", "Test dashboard", panels, host_ip="test")
    win.resize(900, 600)
    win.show()
    _pump(qapp, lambda: win._layout_ready)
    assert win._layout_ready
    win._applying_until = 0.0
    return win


def _close(win):
    win._layout_ready = False
    win.hide()
    win.deleteLater()


# --- store --------------------------------------------------------------------

def test_store_add_rename_delete_and_active(ini):
    store = LayoutStore(QSettings(ini, QSettings.Format.IniFormat), "dashboard/client/test")
    snap = LayoutSnapshot(geometry=b"\x01\x02", state=b"\x03", popped=["beta"], popped_geometry={"beta": b"\x04"})
    store.put("Lab", snap)
    store.put("Night", LayoutSnapshot(state=b"\x05"))
    assert store.names() == ["Lab", "Night"]
    got = store.get("lab")                       # names match case-insensitively
    assert got.state == b"\x03" and got.popped == ["beta"] and got.popped_geometry == {"beta": b"\x04"}

    store.put("Lab", LayoutSnapshot(state=b"\x09"))   # overwrite keeps the position
    assert store.names() == ["Lab", "Night"] and store.get("Lab").state == b"\x09"

    store.active = "Lab"
    store.rename("Lab", "Day")
    assert store.names() == ["Day", "Night"] and store.active == "Day"
    store.delete("Day")
    assert store.names() == ["Night"] and store.active == ""


def test_store_rejects_bad_names(ini):
    store = LayoutStore(QSettings(ini, QSettings.Format.IniFormat), "g")
    store.put("Lab", LayoutSnapshot(state=b"\x01"))
    assert store.validate_name("  ") is not None
    assert store.validate_name(DEFAULT_NAME.lower()) is not None
    assert store.validate_name(UNSAVED_LABEL) is not None
    assert store.validate_name("LAB") is not None
    assert store.validate_name("Lab", renaming="Lab") is None
    assert store.validate_name("Other") is None
    assert store.unique_name("Lab") == "Lab (2)"


# --- window -------------------------------------------------------------------

def test_first_launch_shows_default_and_autosaves_a_resize(qapp, ini):
    win = _make_window(qapp)
    try:
        assert win._layouts.active == DEFAULT_NAME
        assert win._layout_picker.dropdown.text() == DEFAULT_NAME
        assert not win._layout_picker.remove_btn.isEnabled()
        win._layout_save_timer.stop()
        win.resize(1000, 650)
        _pump(qapp, rounds=5)
        assert win._layout_save_timer.isActive()        # resize schedules the autosave
        assert win._layouts.modified
        assert win._layout_picker.dropdown.text().endswith("•")
    finally:
        _close(win)


def test_named_layout_add_apply_and_reopen(qapp, ini, monkeypatch):
    win = _make_window(qapp)
    try:
        win.panel("gamma").hide()
        _pump(qapp, rounds=5)
        monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Compact", True)))
        win._add_layout()
        assert win._layouts.names() == ["Compact"] and win._layouts.active == "Compact"
        assert not win._layouts.modified
        assert win._layout_picker.dropdown.text() == "Compact"
        assert win._layout_picker.remove_btn.isEnabled()

        win._panel_action_triggered(win.panel("gamma"), True)    # a user change
        _pump(qapp, rounds=5)
        assert win._layouts.modified and not win.panel("gamma").isHidden()

        win._select_layout("Compact")
        _pump(qapp, rounds=5)
        assert win.panel("gamma").isHidden()
        assert not win._layouts.modified
        win._save_layout()
    finally:
        _close(win)

    # The next launch opens to the working layout and still names the selection.
    win2 = _make_window(qapp)
    try:
        assert win2.panel("gamma").isHidden()
        assert win2._layouts.active == "Compact"
        assert win2._layout_picker.dropdown.text() == "Compact"
    finally:
        _close(win2)


def test_row_buttons_rename_overwrite_delete(qapp, ini, monkeypatch):
    win = _make_window(qapp)
    try:
        monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("One", True)))
        win._add_layout()
        picker = win._layout_picker
        assert picker.row(DEFAULT_NAME).buttons == {}
        assert set(picker.row("One").buttons) == {"rename", "overwrite", "delete"}

        monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Two", True)))
        picker.row("One").buttons["rename"].click()
        _pump(qapp, lambda: win._layouts.names() == ["Two"])
        assert win._layouts.names() == ["Two"] and win._layouts.active == "Two"

        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
        win.panel("beta").hide()
        _pump(qapp, rounds=5)
        picker.row("Two").buttons["overwrite"].click()
        _pump(qapp, lambda: not win._layouts.modified)
        win.panel("beta").show()
        win._select_layout("Two")
        _pump(qapp, rounds=5)
        assert win.panel("beta").isHidden()             # the overwrite stored the hidden panel

        picker.remove_btn.click()                        # '-' deletes the selected layout
        _pump(qapp, lambda: win._layouts.names() == [])
        assert win._layouts.names() == [] and win._layouts.active == ""
        assert picker.dropdown.text() == UNSAVED_LABEL
    finally:
        _close(win)


def test_discard_keeps_named_layouts(qapp, ini, monkeypatch):
    win = _make_window(qapp)
    try:
        monkeypatch.setattr(QInputDialog, "getText", staticmethod(lambda *a, **k: ("Keep", True)))
        win._add_layout()
        win._save_layout()
        win._discard_saved_layout("test")
        assert win._settings.value(win._layout_key("state")) is None
        assert win._layouts.names() == ["Keep"]
        assert win._layouts.active == DEFAULT_NAME
    finally:
        _close(win)


def test_layout_menu_keeps_per_layout_actions_in_manage(qapp, ini, monkeypatch):
    """The Layout menu's top level: the layouts, then Save / Save as new /
    Revert, then one "Manage layouts" submenu -- each saved layout's save-over,
    rename and delete live in its own submenu there, never at the top."""
    win = _make_window(qapp)
    try:
        for name in ("One", "Two"):
            monkeypatch.setattr(QInputDialog, "getText",
                                staticmethod(lambda *a, n=name, **k: (n, True)))
            win._add_layout()
        win._rebuild_layout_menu()
        top = [a.text() for a in win._layout_menu.actions() if not a.isSeparator()]
        assert top == [DEFAULT_NAME, "One", "Two", "Save 'Two'", "Save as new layout…",
                       "Revert to 'Two'", "Put panels back as before", "Auto-arrange", "Manage layouts"]
        assert not any("Rename" in t or "Delete" in t for t in top)
        manage = [a for a in win._layout_menu.actions() if a.text() == "Manage layouts"][0].menu()
        subs = {a.text(): a.menu() for a in manage.actions() if a.menu() is not None}
        assert set(subs) == {"One", "Two"}
        assert [a.text() for a in subs["One"].actions()] == ["Save current over it", "Rename…",
                                                              "Delete…"]
        assert {a.text() for a in manage.actions() if not a.isSeparator()} >= {
            "Import from file…", "Export current to file…"}
        # deleting from the submenu acts on THAT layout, not the active one
        monkeypatch.setattr(QMessageBox, "question",
                            staticmethod(lambda *a, **k: QMessageBox.StandardButton.Yes))
        subs["One"].actions()[2].trigger()
        assert win._layouts.names() == ["Two"] and win._layouts.active == "Two"
        # Default selected: Save is off (it is built in)
        win._select_layout(DEFAULT_NAME)
        _pump(qapp, rounds=5)
        win._rebuild_layout_menu()
        save = [a for a in win._layout_menu.actions() if a.text() == "Save"][0]
        assert not save.isEnabled()
    finally:
        _close(win)


# --- fit on open --------------------------------------------------------------

class _Block(QLabel):
    """A panel body with a fixed minimum size."""

    def __init__(self, size):
        super().__init__("block")
        self._size = QSize(*size)

    def minimumSizeHint(self):
        return self._size

    sizeHint = minimumSizeHint


def _open_blocks(qapp, width, resize=None):
    """A dashboard of three side-by-side panels, each *width* wide, opened and settled."""
    panels = [dw.PanelPlacement(ClientPanel(pid, pid.upper(), lambda: _Block((width, 150))), area=area)
              for pid, area in (("alpha", "left"), ("beta", "center"), ("gamma", "right"))]
    win = dw.DashboardMainWindow("client", "Test dashboard", panels, host_ip="fit")
    win.set_auto_layout_hints({pid: {"min": (width, 180)} for pid in ("alpha", "beta", "gamma")})
    if resize:
        win.resize(*resize)
    win.show()
    _pump(qapp, lambda: win._layout_ready)
    _pump(qapp, lambda: win._put_back_btn.isVisible(), rounds=80)      # the check runs 300 ms after
    _pump(qapp, lambda: win._auto_target is None and not win._auto_on_open, rounds=800)
    _pump(qapp, rounds=30)
    return win


def _too_wide(qapp):
    """Three of these panels need more width than the test screen has, one does not."""
    return qapp.primaryScreen().availableGeometry().width() // 2


def test_open_leaves_a_layout_that_fits_alone(qapp, ini):
    win = _open_blocks(qapp, 120, resize=(600, 500))
    try:
        assert not win._put_back_btn.isVisible() and win._undo is None
        assert not win.isMaximized()
        assert len({win.dockWidgetArea(p) for p in win._panels}) > 1       # still where they were
    finally:
        _close(win)


def test_open_fits_a_layout_too_big_and_put_back_is_respected(qapp, ini):
    width = _too_wide(qapp)
    win = _open_blocks(qapp, width)
    try:
        avail = win.screen().availableGeometry()
        assert win._put_back_btn.isVisible() and win._put_back_act.isEnabled()
        assert win.minimumSizeHint().width() <= avail.width()
        assert not win._partly_off_screen()
        win._put_back_btn.click()
        _pump(qapp, rounds=60)
        assert win.minimumSizeHint().width() > avail.width()              # the wide layout is back
        assert not win._put_back_btn.isVisible()
        win._save_layout()
    finally:
        _close(win)
    again = _open_blocks(qapp, width)
    try:                                                                  # and is not fitted again here
        assert not again._put_back_btn.isVisible()
        assert again.minimumSizeHint().width() > again.screen().availableGeometry().width()
    finally:
        _close(again)


def test_replaced_layout_can_be_put_back_after_a_restart(qapp, ini, monkeypatch):
    width = _too_wide(qapp)
    win = _open_blocks(qapp, width)
    win._save_layout()
    _close(win)
    again = _open_blocks(qapp, width)
    try:
        assert not again._put_back_btn.isVisible()                        # the fitted layout fits
        assert again._put_back_act.isEnabled()
        monkeypatch.setattr(again, "_screen_key", lambda: "other")        # now on another screen
        again._put_layout_back()
        _pump(qapp, rounds=60)
        assert again.minimumSizeHint().width() > again.screen().availableGeometry().width()
        assert not again._settings.value(again._layout_key("fit_on_open_skip"))
    finally:
        _close(again)


def test_window_across_two_monitors_is_not_off_screen(qapp, ini, monkeypatch):
    class _Screen:
        def __init__(self, x):
            self._x = x

        def geometry(self):
            return QRect(self._x, 0, 800, 800)

        def availableGeometry(self):
            return QRect(self._x, 0, 800, 760)

    win = _make_window(qapp)
    try:
        monkeypatch.setattr(dw.QApplication, "screens", staticmethod(lambda: [_Screen(0), _Screen(800)]))
        frame = QRect(100, 0, 1400, 790)
        monkeypatch.setattr(win, "frameGeometry", lambda: frame)
        assert not win._partly_off_screen()
        frame = QRect(100, 0, 1600, 790)
        assert win._partly_off_screen()
    finally:
        _close(win)


# --- small helps --------------------------------------------------------------

class _Sup(QObject):
    state_changed = pyqtSignal(object)

    def __init__(self, state):
        super().__init__()
        self.state, self.calls, self.server_id = state, [], "x"

    def __getattr__(self, name):
        if name in ("start", "stop", "restart", "reset_and_start"):
            return lambda: self.calls.append(name)
        raise AttributeError(name)


def _menu_entry(win, label, text):
    win._rebuild_servers_menu()
    sub = next(a.menu() for a in win._servers_menu.actions() if a.menu() is not None and label in a.text())
    return next(a for a in sub.actions() if a.text() == text)


def test_servers_menu_asks_before_ending_a_live_server_and_names_a_crashed_one(qapp, ini):
    win = _make_window(qapp)
    mon, bri = _Sup(SupervisorState.RUNNING), _Sup(SupervisorState.FAILED)
    win._supervisors = {"monitor": mon, "bristol": bri}
    win._supervisor_labels = {"monitor": "Monitor", "bristol": "Bristol Wavemeter"}
    asked, answer = [], [False]
    win.set_server_confirm(lambda parent, sid, action: (asked.append((sid, action)), answer[0])[1])
    try:
        _menu_entry(win, "Monitor", "Stop").trigger()
        _menu_entry(win, "Monitor", "Restart").trigger()
        assert mon.calls == [] and asked == [("monitor", "stop"), ("monitor", "restart")]
        answer[0] = True
        _menu_entry(win, "Monitor", "Stop").trigger()
        assert mon.calls == ["stop"]
        mon.state = SupervisorState.IDLE
        del asked[:]
        _menu_entry(win, "Monitor", "Restart").trigger()
        assert mon.calls == ["stop", "restart"] and asked == []       # nothing live to end
        win._refresh_counts()
        assert "1 crashed: Bristol Wavemeter" in win._counts_btn.text()
    finally:
        win._supervisors = {}
        _close(win)


def test_closing_a_panel_says_how_to_open_it_again(qapp, ini):
    win = _make_window(qapp)
    try:
        win._by_id["beta"].header().close_clicked.emit()
        _pump(qapp, rounds=3)
        assert win._by_id["beta"].isHidden()
        assert win.statusBar().currentMessage().startswith("BETA closed.  To open it again")
        win.statusBar().clearMessage()
        win._select_layout(DEFAULT_NAME)                 # panels shown and hidden by a layout: no message
        _pump(qapp, rounds=3)
        assert "closed" not in win.statusBar().currentMessage()
    finally:
        _close(win)


def test_layout_that_crashed_the_restore_is_kept(qapp, ini):
    win = _make_window(qapp)
    win._by_id["gamma"].hide()
    _pump(qapp, rounds=3)
    win._save_layout()
    win._settings.setValue(win._layout_key("restore_pending"), True)      # as after a crash
    win._settings.sync()
    _close(win)
    again = _make_window(qapp)
    try:
        assert again._layouts.active == DEFAULT_NAME and not again._by_id["gamma"].isHidden()
        assert again._layouts.names() == [again.RECOVERED_LAYOUT]
        assert again.RECOVERED_LAYOUT in again.statusBar().currentMessage()
        again._select_layout(again.RECOVERED_LAYOUT)
        _pump(qapp, rounds=3)
        assert again._by_id["gamma"].isHidden()
    finally:
        _close(again)


def test_start_is_offered_after_a_server_gave_up(qapp):
    panel = ServerPanel("x", "X", None)
    panel.header().set_state(SupervisorState.FAILED)
    assert panel.header()._start_btn.isEnabled()
    panel.deleteLater()


def test_show_recent_errors_clears_an_old_search(qapp):
    log = LogPanel(["als"])
    log._search.setText("something else")
    log.append("als", "ERROR it broke")
    assert "it broke" not in log._view._editor.toPlainText()
    log.show_errors_only()
    _pump(qapp, rounds=30)
    assert log._search.text() == "" and "it broke" in log._view._editor.toPlainText()
    log.deleteLater()


def test_panel_shortcut_brings_a_covered_panel_forward(qapp, ini):
    from PyQt6.QtGui import QShortcutEvent
    win = _make_window(qapp)
    try:
        a, b = win.panel("alpha"), win.panel("beta")
        win.tabifyDockWidget(a, b)
        a.show(); b.show(); b.raise_()
        _pump(qapp, rounds=20)
        action = win._panel_actions[a.panel_id]

        def press():
            QApplication.sendEvent(action, QShortcutEvent(action.shortcut(), 0))
            _pump(qapp, rounds=20)

        assert a.visibleRegion().isEmpty() and action.isChecked()
        press()                                          # covered: comes forward, stays ticked
        assert not a.visibleRegion().isEmpty() and action.isChecked()
        press()                                          # in front: closes, as before
        assert a.isHidden() and not action.isChecked()
        press()                                          # closed: opens, as before
        assert not a.isHidden() and action.isChecked()
        b.raise_(); _pump(qapp, rounds=20)
        action.trigger(); _pump(qapp, rounds=20)                    # the menu entry itself still closes
        assert a.isHidden()
    finally:
        _close(win)


# --- a panel that gets its content late ----------------------------------------

class _LateBody(QLabel):
    def content_loaded(self):
        return self.minimumWidth() > 0


def _late_window(qapp, body):
    make = {"alpha": lambda: body}
    panels = [dw.PanelPlacement(ClientPanel(pid, pid, make.get(pid, lambda pid=pid: QLabel(pid))), area=area)
              for pid, area in (("alpha", "bottom"), ("beta", "bottom"), ("gamma", "right"))]
    win = dw.DashboardMainWindow("client", "Test dashboard", panels, host_ip="test")
    if win.width() < 700:
        win.resize(700, 600)
    win.show()
    _pump(qapp, lambda: win._layout_ready)
    _pump(qapp, rounds=40)
    return win


def _load(qapp, win, body, width=400, height=300):
    body.setMinimumSize(width, height)
    _pump(qapp, lambda: not win._late_panels)
    _pump(qapp, rounds=80)
    assert not win._late_panels


def test_a_panel_that_loads_late_does_not_squeeze_the_others(qapp, ini):
    body = _LateBody("waiting")
    win = _late_window(qapp, body)
    _load(qapp, win, body)
    assert not win._user_changed_layout            # its growth is not the user's change
    sizes = {p.panel_id: p.size() for p in win._panels}
    win._save_layout()
    _close(win)

    body = _LateBody("waiting")
    win = _late_window(qapp, body)
    assert win.panel("alpha").width() >= 400       # room held before the content is there
    assert {p.panel_id: p.size() for p in win._panels} == sizes
    _load(qapp, win, body)
    assert {p.panel_id: p.size() for p in win._panels} == sizes
    win._release_late_panels()
    _close(win)


def test_fit_runs_again_when_the_late_panel_is_too_big(qapp, ini, monkeypatch):
    body = _LateBody("waiting")
    win = _late_window(qapp, body)
    calls = []
    monkeypatch.setattr(win, "_fit_on_open", lambda: calls.append(1))
    _load(qapp, win, body)
    assert calls == [1]
    _close(win)
