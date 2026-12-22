"""Plain-language "What is this?" help for panels, buttons and pills.

The text lives on the thing it explains::

    set_help(self.pause_button, "Keeps the queue from starting new jobs ...",
             title="Pause", colors="Amber: paused.")

and is looked up from the widget under the mouse outwards, so a widget with no
text of its own shows its card's or its panel's.  It is kept as Qt's own
``whatsThis`` text, so Qt's point-and-click help mode shows it too.

It is shown from a panel header's "?" (:func:`show_help`), from the last entry
of a right-click menu (:func:`add_help_action`), by a right-click where there
is no menu (:func:`enable_right_click_help`), and in the point mode started by
the note's "Point at something" button.

Showing help reads text and nothing else: it never contacts a server or
presses anything.  Hover texts (``setToolTip``) are separate and stay as they
are.
"""

from __future__ import annotations

import html
from dataclasses import dataclass
from typing import Optional, Union

from PyQt6 import sip
from PyQt6.QtCore import QEvent, QObject, QPoint, Qt
from PyQt6.QtGui import QAction, QContextMenuEvent, QCursor
from PyQt6.QtWidgets import (
    QAbstractButton,
    QApplication,
    QFrame,
    QGraphicsView,
    QHBoxLayout,
    QLabel,
    QMenu,
    QMenuBar,
    QPushButton,
    QTabBar,
    QTabWidget,
    QVBoxLayout,
    QWhatsThis,
    QWidget,
)

from waxx.util.dashboard import theme

LABEL = "What is this?"
NOTE_WIDTH = 360
_TITLE, _TEXT, _COLORS = "help_title", "help_text", "help_colors"


@dataclass(frozen=True)
class HelpText:
    text: str
    title: str = ""
    colors: str = ""

    def as_html(self) -> str:
        parts = []
        if self.title:
            parts.append(f"<b>{html.escape(self.title)}</b>")
        parts.append(html.escape(self.text))
        if self.colors:
            parts.append(f"<b>Colors.</b> {html.escape(self.colors)}")
        return "".join(f"<p>{p}</p>" for p in parts)


HelpSource = Union[QWidget, QAction, HelpText, None]


class _PassOnRightClick(QObject):
    """Qt drops a right-click on a grayed-out button.  Hand it to what the
    button sits on, so that the button can still be explained."""

    def eventFilter(self, button, ev):  # noqa: N802 - Qt API
        if ev.type() != QEvent.Type.ContextMenu or button.isEnabled():
            return False
        parent = button.parentWidget()
        if parent is None:
            return False
        at = ev.globalPos()
        QApplication.sendEvent(parent, QContextMenuEvent(ev.reason(), parent.mapFromGlobal(at), at))
        return True


_disabled_buttons: Optional[_PassOnRightClick] = None


def set_help(target, text: Union[str, HelpText], *, title: str = "", colors: str = ""):
    """Give a widget or a menu action its help text (a HelpText where several
    things share one).  Returns *target*."""
    if isinstance(text, HelpText):
        text, title, colors = text.text, text.title, text.colors
    target.setProperty(_TITLE, title)
    target.setProperty(_TEXT, text)
    target.setProperty(_COLORS, colors)
    target.setWhatsThis(HelpText(text, title, colors).as_html() if text else "")
    if text and isinstance(target, QAbstractButton):
        global _disabled_buttons
        if _disabled_buttons is None or sip.isdeleted(_disabled_buttons):
            _disabled_buttons = _PassOnRightClick()
        target.installEventFilter(_disabled_buttons)
    return target


def own_help(target) -> Optional[HelpText]:
    """The text set on *target* itself, or None."""
    text = target.property(_TEXT)
    if not text:
        return None
    return HelpText(text, target.property(_TITLE) or "", target.property(_COLORS) or "")


def help_for(source: HelpSource) -> Optional[HelpText]:
    """The help for *source*: its own, or the nearest parent's that has one."""
    if source is None or isinstance(source, HelpText):
        return source
    if isinstance(source, QAction):
        return own_help(source)
    while source is not None:
        found = own_help(source)
        if found is not None:
            return found
        source = source.parentWidget()
    return None


class HelpNote(QFrame):
    """The note itself.  Esc or a click elsewhere closes it."""

    def __init__(self, item: HelpText, *, more: tuple[HelpText, ...] = (),
                 parent: Optional[QWidget] = None):
        super().__init__(parent, Qt.WindowType.Popup)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        self.setObjectName("HelpNote")
        self.setStyleSheet(
            f"QFrame#HelpNote {{ background: {theme.BG_RAISED}; border: 1px solid {theme.ACCENT}; }}"
            f"QFrame#HelpNote QLabel {{ color: {theme.FG}; font-size: 12px; font-weight: normal; }}")
        self.setFixedWidth(NOTE_WIDTH)
        self.item = item
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(8)
        self._lay = lay
        self._add(item)

        row = QHBoxLayout()
        self.more_button: Optional[QPushButton] = None
        if more:
            self.more_button = QPushButton("Explain the menu", self)
            self.more_button.clicked.connect(lambda _c=False: self._show_more(more))
            row.addWidget(self.more_button)
        row.addStretch(1)
        self.point_button = QPushButton("Point at something", self)
        self.point_button.setToolTip("Then click any button or number to see what it is.\n"
                                     "That click only explains it; it does not press it.")
        self.point_button.clicked.connect(self._point)
        row.addWidget(self.point_button)
        for b in (self.more_button, self.point_button):
            if b is not None:
                b.setAutoDefault(False)
        self._row = row
        lay.addLayout(row)

    def _add(self, item: HelpText, at: int = -1) -> None:
        label = QLabel(item.as_html().replace("<p>", "<p style='margin: 0 0 6px 0'>"), self)
        label.setTextFormat(Qt.TextFormat.RichText)
        label.setWordWrap(True)
        self._lay.insertWidget(at, label)
        label.show()                    # one added to an open note is not shown by itself

    def _show_more(self, more: tuple[HelpText, ...]) -> None:
        self.more_button.hide()
        for item in more:
            self._add(item, self._lay.count() - 1)
        self.place(self.pos())

    def _point(self) -> None:
        self.close()
        QWhatsThis.enterWhatsThisMode()

    def place(self, at: QPoint) -> None:
        """Move to *at*, kept inside that screen."""
        self._lay.activate()
        self.resize(NOTE_WIDTH, self._lay.totalHeightForWidth(NOTE_WIDTH))
        screen = QApplication.screenAt(at) or QApplication.primaryScreen()
        if screen is not None:
            area = screen.availableGeometry()
            at = QPoint(max(area.left(), min(at.x(), area.right() - self.width())),
                        max(area.top(), min(at.y(), area.bottom() - self.height())))
        self.move(at)


_open_note: Optional[HelpNote] = None      # a note without a parent has no other owner


def show_help(source: HelpSource, *, near: Optional[QWidget] = None,
              more: tuple[HelpText, ...] = ()) -> Optional[HelpNote]:
    """Open the note for *source*, under *near* (default: at the mouse)."""
    item = help_for(source)
    if item is None:
        return None
    parent = near or (source if isinstance(source, QWidget) else None)
    global _open_note
    note = _open_note = HelpNote(item, more=more,
                                 parent=parent.window() if parent is not None else None)
    note.place(near.mapToGlobal(QPoint(0, near.height() + 2)) if near is not None else QCursor.pos())
    note.show()
    return note


def _menu_items_help(menu: QMenu) -> tuple[HelpText, ...]:
    """The texts of the menu's own entries (and its submenus'), in order."""
    out: list[HelpText] = []
    for act in menu.actions():
        for item in ((own_help(act),) if act.menu() is None
                     else (own_help(act), *_menu_items_help(act.menu()))):
            if item is not None and item not in out:
                out.append(item)
    return tuple(out)


def add_help_action(menu: QMenu, source: HelpSource, *,
                    more: tuple[HelpText, ...] = ()) -> Optional[QAction]:
    """Append "What is this?" to *menu*, for *source*.  Added last, so the
    entries people already know stay where they are.  Nothing is added when
    *source* has no text.  Entries of the menu with a text of their own
    (``set_help`` on the action), and *more*, are explained behind the note's
    button."""
    item = help_for(source)
    if item is None:
        return None
    menu.addSeparator()
    act = menu.addAction(LABEL)
    act.setObjectName("whats_this")
    act.triggered.connect(lambda _c=False: show_help(
        help_for(source), more=(*more, *_menu_items_help(menu))))
    return act


class _RightClickHelp(QObject):
    """Offers "What is this?" for right-clicks nothing below *root* used."""

    def eventFilter(self, root, ev):  # noqa: N802 - Qt API
        if ev.type() != QEvent.Type.ContextMenu:
            return False
        menu = self.menu_at(root, root.mapFromGlobal(ev.globalPos()))
        if menu is None:
            return False
        menu.aboutToHide.connect(menu.deleteLater)
        menu.popup(ev.globalPos())
        ev.accept()
        return True

    @staticmethod
    def menu_at(root: QWidget, pos: QPoint) -> Optional[QMenu]:
        hit = root.childAt(pos) or root
        w = hit
        while w is not None and w is not root:
            if isinstance(w, QGraphicsView):
                return None             # plots and images have a right-click of their own
            w = w.parentWidget()
        if isinstance(hit, QTabBar) and isinstance(hit.parentWidget(), QTabWidget):
            page = hit.parentWidget().widget(hit.tabAt(hit.mapFrom(root, pos)))
            hit = page or hit           # a tab's name is explained by its page's text
        item = help_for(hit)
        if item is None:
            return None
        menu = QMenu(root)
        act = menu.addAction(LABEL)
        act.setObjectName("whats_this")
        act.triggered.connect(lambda _c=False: show_help(item))
        return menu


def enable_right_click_help(root: QWidget) -> None:
    """Right-clicking anything in *root* that has no menu of its own offers
    "What is this?" (menus that exist are not touched)."""
    helper = _RightClickHelp(root)
    root.installEventFilter(helper)


def add_panel_entry(menu: QMenu, panels, widget: Optional[QWidget] = None,
                    pos: Optional[QPoint] = None) -> Optional[QAction]:
    """Add "What is <panel>?" for the title bar or tab under the mouse to the
    dashboard's right-click menu ("What is this?" for a menu or a button)."""
    pos = QCursor.pos() if pos is None else pos
    widget = QApplication.widgetAt(pos) if widget is None else widget
    if isinstance(widget, QTabBar):
        label = widget.tabText(widget.tabAt(widget.mapFromGlobal(pos)))
        widget = next((p.header() for p in panels if p.label == label), None)
    item = help_for(widget)
    if isinstance(widget, QMenuBar):
        act = widget.actionAt(widget.mapFromGlobal(pos))
        item = help_for(act) or item
    if item is None:
        return None
    is_panel = any(p.label == item.title for p in panels)
    menu.addSeparator()
    act = menu.addAction(f"What is {item.title}?" if is_panel else LABEL)
    act.setObjectName("whats_this")
    act.triggered.connect(lambda _c=False: show_help(item))
    return act


__all__ = ["HelpNote", "HelpText", "LABEL", "add_help_action", "add_panel_entry",
           "enable_right_click_help", "help_for", "own_help", "set_help", "show_help"]
