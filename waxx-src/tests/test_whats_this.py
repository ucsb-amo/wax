"""The "What is this?" help (waxx.util.dashboard.whats_this)."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path

import pytest

pytest.importorskip("PyQt6")

from PyQt6.QtCore import QEvent, QPoint, Qt
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import (QApplication, QGraphicsView, QMainWindow, QMenu, QPushButton,
                             QVBoxLayout, QWhatsThis, QWidget)

import waxx
from waxx.util.dashboard import whats_this as wt
from waxx.util.dashboard.help_list import as_markdown, collect
from waxx.util.dashboard.panel_container import ClientPanel, ServerPanel
from waxx.util.dashboard.panel_window import PanelWindow


@pytest.fixture(scope="module")
def app():
    yield QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def _close_notes(app):
    yield
    QWhatsThis.leaveWhatsThisMode()
    for w in app.topLevelWidgets():
        if isinstance(w, (wt.HelpNote, QMenu)):
            w.close()


class _Body(QWidget):
    def __init__(self):
        super().__init__()
        box = QVBoxLayout(self)
        self.pressed = []
        self.known = wt.set_help(QPushButton("known"), "Does a thing.", title="Known", colors="Red: on.")
        self.plain = QPushButton("plain")
        self.off = wt.set_help(QPushButton("off"), "Off now.", title="Off")
        self.off.setEnabled(False)
        self.own_menu = QPushButton("own menu")
        self.own_menu.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.picture = QGraphicsView()
        for w in (self.known, self.plain, self.off, self.own_menu, self.picture):
            box.addWidget(w)
        for w in (self.known, self.plain, self.off, self.own_menu):
            w.clicked.connect(lambda _c=False, t=w.text(): self.pressed.append(t))


@pytest.fixture
def panel(app):
    win = QMainWindow()
    dock = ServerPanel("demo", "Demo panel", _Body)
    dock.set_help("Shows a demo.", "Green: fine.", server="Serves the demo.")
    win.addDockWidget(Qt.DockWidgetArea.LeftDockWidgetArea, dock)
    dock.realize_body()
    win.resize(500, 400)
    win.show()
    app.processEvents()
    yield dock
    win.close()


def _right_click(app, widget):
    """The menu a right-click on *widget* opens, or None."""
    win = widget.window()
    QTest.mouseClick(win.windowHandle(), Qt.MouseButton.RightButton,
                     pos=widget.mapTo(win, widget.rect().center()))
    menu = app.activePopupWidget()
    assert menu is None or isinstance(menu, QMenu)
    return menu


def _note(app):
    return next((w for w in app.topLevelWidgets() if isinstance(w, wt.HelpNote) and w.isVisible()), None)


def test_nearest_text_wins(panel):
    body = panel.body_widget()
    assert wt.help_for(body.known).text == "Does a thing."
    assert wt.help_for(body.plain) == wt.HelpText("Shows a demo.", "Demo panel", "Green: fine.")
    assert wt.help_for(QPushButton("alone")) is None


def test_header_button_opens_the_note(app, panel):
    header = panel.header()
    order = [header._layout.indexOf(b) for b in (header._help_btn, header._popout_btn, header._close_btn)]
    assert order == sorted(order) and order[0] > 0
    header._help_btn.click()
    note = _note(app)
    assert note.item.text == "Shows a demo." and note.item.title == "Demo panel"
    QTest.keyClick(note, Qt.Key.Key_Escape)
    assert _note(app) is None


def test_no_text_no_button(app):
    dock = ClientPanel("x", "X", _Body)
    assert dock.header()._help_btn.isHidden()
    dock.set_help("")
    assert dock.header()._help_btn.isHidden()


def test_server_menu_keeps_its_entries_and_ends_with_help(app, panel):
    header = panel.header()
    texts = [a.text() for a in header._pill.menu_.actions() if a.text()]
    assert texts == ["Start", "Stop", "Restart", wt.LABEL]
    header._pill.menu_.actions()[-1].trigger()
    assert _note(app).item.text == "Serves the demo."


def test_right_click_where_there_was_no_menu(app, panel):
    body = panel.body_widget()
    for w, text in ((body.known, "Does a thing."), (body.plain, "Shows a demo."), (body.off, "Off now.")):
        menu = _right_click(app, w)
        assert [a.text() for a in menu.actions()] == [wt.LABEL], w.text()
        menu.actions()[0].trigger()
        menu.close()
        assert _note(app).item.text == text
        _note(app).close()
        app.processEvents()
    assert body.pressed == []


def test_right_click_menus_that_exist_are_left_alone(app, panel):
    body = panel.body_widget()
    asked = []
    body.own_menu.customContextMenuRequested.connect(asked.append)
    assert _right_click(app, body.own_menu) is None and len(asked) == 1
    assert _right_click(app, body.picture.viewport()) is None    # plots bring their own


def test_works_in_a_popped_out_window(app, panel):
    win = PanelWindow(panel)
    win.show()
    app.processEvents()
    assert _right_click(app, panel.header()._title) is not None
    app.activePopupWidget().close()
    panel.header()._help_btn.click()
    assert _note(app).item.text == "Shows a demo."
    _note(app).close()
    win.give_back()
    panel.reattach()


def test_pointing_explains_and_does_not_press(app, panel):
    body = panel.body_widget()
    seen = []

    class Spy(QWidget):
        def eventFilter(self, obj, ev):
            if ev.type() == QEvent.Type.WhatsThis and isinstance(obj, QWidget):
                seen.append(obj)
            return False
    spy = Spy()
    app.installEventFilter(spy)
    try:
        note = wt.show_help(body)
        note.point_button.click()
        assert QWhatsThis.inWhatsThisMode()
        win = body.window()
        QTest.mouseClick(win.windowHandle(), Qt.MouseButton.LeftButton,
                         pos=body.known.mapTo(win, body.known.rect().center()))
    finally:
        app.removeEventFilter(spy)
        QWhatsThis.hideText()
    assert body.known in seen and body.pressed == []
    assert not QWhatsThis.inWhatsThisMode()


def test_add_help_action_is_last_and_explains_the_entries(app):
    owner = wt.set_help(QPushButton("b"), "A button.", title="B")
    menu = QMenu()
    wt.set_help(menu.addAction("One"), "Does one.", title="One")
    wt.add_help_action(menu, owner, more=(wt.HelpText("A state.", "State"),))
    assert menu.actions()[-1].text() == wt.LABEL
    menu.actions()[-1].trigger()
    note = _note(app)
    small = note.height()
    note.more_button.click()
    assert note.height() > small
    bare = QMenu()
    assert wt.add_help_action(bare, QPushButton("no text")) is None and bare.actions() == []


def test_text_is_shown_as_written():
    html = wt.HelpText("a < b & c", "T").as_html()
    assert "a &lt; b &amp; c" in html


def test_dashboard_menu_names_the_panel(app, panel):
    menu = QMenu()
    title = panel.header()._title
    act = wt.add_panel_entry(menu, [panel], widget=title, pos=QPoint(0, 0))
    assert act.text() == "What is Demo panel?" and menu.actions()[-1] is act


def test_every_text_is_short_and_has_a_title():
    entries = collect([Path(waxx.__file__).parent])
    assert len(entries) > 150
    for e in entries:
        assert e.title, f"{e.file}:{e.line} has no title"
        assert len(e.text.split()) <= 50, f"{e.file}:{e.line} is long; two or three short sentences"
    assert "Edit the code" in as_markdown(entries)
