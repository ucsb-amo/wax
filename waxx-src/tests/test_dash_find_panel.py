"""Dashboard: Find panel (Ctrl+F / Ctrl+Shift+F / toolbar) and Bring to front
(Panels menu submenu and the right-click menu).
Offscreen Qt; QSettings is redirected to an INI file in tmp_path (never the registry)."""
import os
import time

import pytest
from PyQt6.QtCore import QSettings, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QLabel, QLineEdit, QVBoxLayout, QWidget

from waxx.util.dashboard import dashboard_window as dw
from waxx.util.dashboard.panel_container import ClientPanel
from waxx.util.dashboard.panel_finder import PanelEntry, match_score, rank_panels


# ---------------------------------------------------------------------------
# Matching (no Qt)
# ---------------------------------------------------------------------------

ENTRIES = [
    PanelEntry("device_control", "Device Control"),
    PanelEntry("run_queue", "Run Queue"),
    PanelEntry("tweezer_awg", "Tweezer AWG"),
    PanelEntry("basler", "Camera Viewer"),
    PanelEntry("monitor", "Monitor"),
]


def _ids(query):
    return [e.panel_id for e in rank_panels(query, ENTRIES)]


def test_empty_query_lists_every_panel_in_menu_order():
    assert _ids("") == [e.panel_id for e in ENTRIES]


def test_prefix_beats_substring_and_case_is_ignored():
    entries = [PanelEntry("a", "Raman Monitor"), PanelEntry("b", "Monitor")]
    assert [e.panel_id for e in rank_panels("MON", entries)] == ["b", "a"]


def test_word_start_and_multi_word_queries():
    assert _ids("awg")[0] == "tweezer_awg"
    assert _ids("tw awg") == ["tweezer_awg"]
    assert _ids("viewer") == ["basler"]


def test_matches_panel_id_too():
    assert _ids("basler") == ["basler"]


def test_letters_in_order_as_a_last_resort():
    assert _ids("rq") == ["run_queue"]
    assert match_score("zzz", ENTRIES[0]) == 0
    assert _ids("zzz") == []


# ---------------------------------------------------------------------------
# Dashboard window
# ---------------------------------------------------------------------------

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
    for _ in range(rounds):
        qapp.processEvents()
        if cond():
            return
        time.sleep(0.01)


def _body(pid):
    w = QWidget()
    lay = QVBoxLayout(w)
    lay.addWidget(QLabel(pid))
    edit = QLineEdit(w)
    edit.setObjectName(f"edit_{pid}")
    lay.addWidget(edit)
    return w


@pytest.fixture
def win(qapp, ini):
    panels = [
        dw.PanelPlacement(ClientPanel(pid, label, lambda pid=pid: _body(pid)),
                          area="right", placement="tab", tab_group="g")
        for pid, label in (("alpha", "Alpha Panel"), ("beta", "Beta Panel"),
                           ("gamma", "Gamma Monitor"))
    ]
    w = dw.DashboardMainWindow("client", "Test dashboard", panels, host_ip="test")
    w.move(0, 0)
    w.resize(900, 600)
    w.show()
    _pump(qapp, lambda: w._layout_ready)
    assert w._layout_ready
    yield w
    if w._finder is not None:
        w._finder.close()
    for pid in list(w._popped):
        w.return_panel(w._by_id[pid])
    w._layout_ready = False
    w.hide()
    _pump(qapp, rounds=5)      # let a closed finder finish deleting first
    w.deleteLater()


def _visible_tab(win, pids=("alpha", "beta", "gamma")):
    """The panel of a tab stack the user can see."""
    shown = [p for p in pids if not win._by_id[p].visibleRegion().isEmpty()]
    assert len(shown) == 1, shown
    return shown[0]


def test_bring_to_front_selects_a_tab_behind_others(qapp, win):
    _pump(qapp, rounds=5)
    behind = next(p for p in ("alpha", "beta", "gamma") if p != _visible_tab(win))
    win.bring_to_front(win._by_id[behind])
    _pump(qapp, lambda: _visible_tab(win) == behind, rounds=50)
    assert _visible_tab(win) == behind
    assert win._by_id[behind].is_flashing()


def test_bring_to_front_focuses_a_body_built_later(qapp, win):
    behind = next(p for p in ("alpha", "beta", "gamma") if p != _visible_tab(win))
    panel = win._by_id[behind]
    assert not panel.is_realized()        # lazy: never shown yet
    win.activateWindow()
    win.bring_to_front(panel)
    _pump(qapp, lambda: panel.is_realized(), rounds=50)
    _pump(qapp, rounds=5)
    focus = QApplication.focusWidget()
    body = panel.body_widget()
    assert focus is not None and (focus is body or body.isAncestorOf(focus))


def test_bring_to_front_reopens_a_closed_panel(qapp, win):
    panel = win._by_id["beta"]
    panel.close()
    _pump(qapp, rounds=5)
    assert panel.isHidden() and not win._panel_actions["beta"].isChecked()
    win.bring_to_front(panel)
    _pump(qapp, lambda: _visible_tab(win) == "beta", rounds=50)
    assert not panel.isHidden() and win._panel_actions["beta"].isChecked()
    assert _visible_tab(win) == "beta"


def test_bring_to_front_raises_a_popped_out_window(qapp, win):
    panel = win._by_id["gamma"]
    win.pop_out(panel)
    _pump(qapp, lambda: panel.is_popped_out())
    pw = win._popped["gamma"]
    pw.showMinimized()
    _pump(qapp, rounds=5)
    win.bring_to_front(panel)
    _pump(qapp, lambda: not pw.isMinimized(), rounds=50)
    assert pw.isVisible() and not pw.isMinimized()
    assert panel.is_popped_out()          # stays in its own window


def test_flash_outline_timeline():
    """Bold outline: 3 blinks, stays, fades out by 15 s."""
    from waxx.util.dashboard.panel_container import _PanelDockBase as P
    b, f, total = P.FLASH_BLINK_MS, P.FLASH_FADE_MS, P.FLASH_TOTAL_MS
    assert P.FLASH_BLINKS == 3 and total == 15000
    on_off = [P._flash_alpha(P, (i + 0.5) * b) for i in range(6)]
    assert on_off == [255, 0, 255, 0, 255, 0]
    assert P._flash_alpha(P, 6 * b + 10) == 255
    assert P._flash_alpha(P, total - f - 10) == 255
    assert 0 < P._flash_alpha(P, total - f / 2) < 255
    assert P._flash_alpha(P, total + 1) is None


def test_flash_draws_then_removes_the_outline(qapp, win, monkeypatch):
    from waxx.util.dashboard.panel_container import _PanelDockBase as P
    monkeypatch.setattr(P, "FLASH_BLINK_MS", 30)
    monkeypatch.setattr(P, "FLASH_FADE_MS", 100)
    monkeypatch.setattr(P, "FLASH_TOTAL_MS", 400)
    panel = win._by_id["alpha"]
    panel.flash()
    assert panel.is_flashing() and panel.outline_alpha() == 255
    assert panel._outline.parentWidget() is panel           # over header + body
    assert panel._outline.geometry() == panel.rect()
    seen = set()
    _pump(qapp, lambda: seen.add(panel.outline_alpha()) or not panel.is_flashing(), rounds=200)
    assert not panel.is_flashing() and panel.outline_alpha() == 0
    assert 0 in seen and 255 in seen and any(0 < a < 255 for a in seen)


def test_flash_on_a_popped_out_panel_outlines_its_window(qapp, win):
    panel = win._by_id["gamma"]
    win.pop_out(panel)
    _pump(qapp, lambda: panel.is_popped_out())
    win.bring_to_front(panel)
    assert panel._outline.window() is win._popped["gamma"]
    assert panel.outline_alpha() == 255
    win.return_panel(panel)                # the window goes, and the outline with it
    _pump(qapp, lambda: panel._outline is None, rounds=50)
    win.bring_to_front(panel)              # docked again: a new outline on the dock
    assert panel._outline.parentWidget() is panel and panel.outline_alpha() == 255


def _menu_texts(menu):
    return [a.text() for a in menu.actions()]


def test_panels_menu_has_find_and_bring_to_front(qapp, win):
    panels_menu = win.menuBar().actions()[0].menu()
    texts = _menu_texts(panels_menu)
    assert texts[0] == "Find panel…" and texts[1] == "Bring to front"
    win._panel_actions["beta"].trigger()        # close beta
    bring = win._bring_menu
    bring.aboutToShow.emit()
    texts = _menu_texts(bring)
    assert texts == ["Alpha Panel", "Beta Panel    (closed)", "Gamma Monitor"]
    bring.actions()[1].trigger()
    _pump(qapp, lambda: _visible_tab(win) == "beta", rounds=50)
    assert _visible_tab(win) == "beta"


def test_right_click_menu_has_find_bring_to_front_and_the_panel_ticks(qapp, win):
    menu = win.createPopupMenu()
    texts = _menu_texts(menu)
    assert texts[0] == "Find panel…" and texts[1] == "Bring to front"
    for pid in ("alpha", "beta", "gamma"):
        assert win._panel_actions[pid] in menu.actions()
    bring = menu.actions()[1].menu()
    assert _menu_texts(bring) == ["Alpha Panel", "Beta Panel", "Gamma Monitor"]
    target = next(p for p in ("alpha", "beta", "gamma") if p != _visible_tab(win))
    label = win._by_id[target].label
    next(a for a in bring.actions() if a.text() == label).trigger()
    _pump(qapp, lambda: _visible_tab(win) == target, rounds=50)
    assert _visible_tab(win) == target
    menu.deleteLater()


def test_finder_filters_and_enter_brings_the_match_to_front(qapp, win):
    finder = win.open_panel_finder()
    _pump(qapp, lambda: finder.isVisible(), rounds=20)
    assert finder.matches() == ["alpha", "beta", "gamma"]
    QTest.keyClicks(finder.search, "gam")
    assert finder.matches() == ["gamma"]
    QTest.keyClick(finder.search, Qt.Key.Key_Return)
    _pump(qapp, lambda: _visible_tab(win) == "gamma", rounds=50)
    assert _visible_tab(win) == "gamma"
    _pump(qapp, lambda: win._finder is None, rounds=20)
    assert win._finder is None             # closed (and deleted) after the pick


def test_finder_arrow_keys_pick_the_next_match(qapp, win):
    finder = win.open_panel_finder()
    QTest.keyClicks(finder.search, "panel")
    assert finder.matches() == ["alpha", "beta"]
    QTest.keyClick(finder.search, Qt.Key.Key_Down)
    assert finder.current_id() == "beta"
    QTest.keyClick(finder.search, Qt.Key.Key_Escape)
    _pump(qapp, lambda: win._finder is None, rounds=20)
    assert win._finder is None


def test_finder_shows_no_match(qapp, win):
    finder = win.open_panel_finder()
    QTest.keyClicks(finder.search, "xyz")
    assert finder.matches() == []
    assert not finder.empty.isHidden()
    QTest.keyClick(finder.search, Qt.Key.Key_Return)   # nothing to pick: no error
    finder.close()


def test_ctrl_f_opens_the_finder_when_no_panel_claims_it(qapp, win):
    win.activateWindow()
    win.setFocus()
    QTest.keyClick(win, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
    _pump(qapp, lambda: win._finder is not None, rounds=20)
    assert win._finder is not None and win._finder.isVisible()


def test_ctrl_shift_f_action_and_toolbar_button_open_the_finder(qapp, win):
    assert win._find_act.shortcut().toString() == "Ctrl+Shift+F"
    win._find_btn.click()
    _pump(qapp, lambda: win._finder is not None, rounds=20)
    assert win._finder is not None and win._finder.isVisible()


def test_a_panels_own_ctrl_f_wins_while_it_has_focus(qapp, win):
    """Device control binds Ctrl+F to its channel search (WidgetWithChildren):
    inside it Ctrl+F stays its own; in any other panel it opens Find panel."""
    from PyQt6.QtGui import QKeySequence, QShortcut
    hits = []
    win.bring_to_front(win._by_id["alpha"])
    _pump(qapp, lambda: win._by_id["alpha"].is_realized(), rounds=50)
    alpha_body = win._by_id["alpha"].body_widget()
    sc = QShortcut(QKeySequence("Ctrl+F"), alpha_body)
    sc.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
    sc.activated.connect(lambda: hits.append(1))
    win.activateWindow()
    win.bring_to_front(win._by_id["alpha"])
    edit = alpha_body.findChild(QLineEdit, "edit_alpha")
    edit.setFocus()
    _pump(qapp, lambda: edit.hasFocus(), rounds=20)
    QTest.keyClick(edit, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
    _pump(qapp, rounds=5)
    assert hits == [1] and win._finder is None

    win.bring_to_front(win._by_id["beta"])
    _pump(qapp, lambda: win._by_id["beta"].is_realized(), rounds=50)
    edit_b = win._by_id["beta"].body_widget().findChild(QLineEdit, "edit_beta")
    edit_b.setFocus()
    _pump(qapp, lambda: edit_b.hasFocus(), rounds=20)
    QTest.keyClick(edit_b, Qt.Key.Key_F, Qt.KeyboardModifier.ControlModifier)
    _pump(qapp, lambda: win._finder is not None, rounds=20)
    assert hits == [1] and win._finder is not None


def test_search_words_find_a_panel_and_sort_below_a_title():
    monitor = PanelEntry("monitor", "Monitor", words="queue run jobs")
    other = PanelEntry("q", "Queue Viewer")
    assert rank_panels("queue", [monitor, other]) == [other, monitor]
    assert rank_panels("jobs", [monitor, other]) == [monitor]
    assert rank_panels("monitor jobs", [monitor, other]) == [monitor]
    assert match_score("obs", monitor) == 0          # only from the start of a search word
