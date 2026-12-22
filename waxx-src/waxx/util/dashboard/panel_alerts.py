"""Red flashing for a panel whose body has raised an alert.

A body calls :meth:`WidgetPanelBase.set_alert` with a short reason (the magnets
are inhibited, the interlock is tripped) and with ``""`` when it is over.  While
it is on, the panel's header flashes red and so does its tab, if it is stacked
with others: the tab is all that shows of a panel behind another one.

The dashboard's style sheet sets the tab colours, and Qt then ignores a single
tab's own colour, so the red tab is a small widget painted over the real one.
It ignores the mouse: the tab under it works as usual.
"""

from __future__ import annotations

from typing import Iterable, Optional

from PyQt6 import sip
from PyQt6.QtCore import QObject, Qt, QTimer
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QMainWindow, QTabBar, QWidget

from waxx.util.dashboard import theme


class _RedTab(QWidget):
    """The red tab: the tab's text on red, over the real tab."""

    def __init__(self, bar: QTabBar):
        super().__init__(bar)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._text = ""

    def cover(self, bar: QTabBar, index: int) -> None:
        if self.parent() is not bar:
            self.setParent(bar)
        self._text = bar.tabText(index)
        self.setGeometry(bar.tabRect(index))
        self.show()
        self.raise_()
        self.update()

    def paintEvent(self, _ev):  # noqa: N802 - Qt API
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(theme.ALERT))
        p.setPen(QColor("white"))
        inner = self.rect().adjusted(4, 0, -4, 0)
        text = p.fontMetrics().elidedText(self._text, Qt.TextElideMode.ElideRight, inner.width())
        p.drawText(inner, Qt.AlignmentFlag.AlignCenter, text)
        p.end()


class PanelAlerts(QObject):
    """Flashes the headers and tabs of the panels with an alert on.

    One timer for all of them, so they flash together; it runs only while an
    alert is on.
    """

    HALF_PERIOD_MS = 500     # red this long, then normal this long

    def __init__(self, window: QMainWindow, panels: Iterable):
        super().__init__(window)
        self._window = window
        self._panels = list(panels)
        self._red_tabs: dict[str, _RedTab] = {}
        self._lit = False
        self._timer = QTimer(self)
        self._timer.setInterval(self.HALF_PERIOD_MS)
        self._timer.timeout.connect(self._tick)
        for panel in self._panels:
            panel.alert_changed.connect(self._on_alert_changed)

    def _on_alert_changed(self, _reason: str) -> None:
        if any(p.alert() for p in self._panels):
            if not self._timer.isActive():
                self._lit = True
                self._timer.start()
        else:
            self._timer.stop()
            self._lit = False
        self._show()

    def _tick(self) -> None:
        self._lit = not self._lit
        self._show()

    def _show(self) -> None:
        for panel in self._panels:
            lit = self._lit and bool(panel.alert())
            panel.header().set_alert_lit(lit)
            self._show_tab(panel, lit)

    def _show_tab(self, panel, lit: bool) -> None:
        red = self._red_tabs.get(panel.panel_id)
        if red is not None and sip.isdeleted(red):   # went with its tab bar
            del self._red_tabs[panel.panel_id]
            red = None
        found = self._tab_of(panel) if lit else None
        if found is None:
            if red is not None:
                red.hide()
            return
        if red is None:
            red = self._red_tabs[panel.panel_id] = _RedTab(found[0])
        red.cover(*found)

    def _tab_of(self, panel) -> Optional[tuple[QTabBar, int]]:
        """The tab bar and index of *panel*'s tab; None when it is not stacked."""
        if not self._window.tabifiedDockWidgets(panel):
            return None
        # Dock tab bars are the window's own children; a tab bar inside a
        # panel's body is not.
        for bar in self._window.findChildren(
                QTabBar, options=Qt.FindChildOption.FindDirectChildrenOnly):
            if bar.isHidden():
                continue
            for i in range(bar.count()):
                if bar.tabText(i) == panel.windowTitle():
                    return bar, i
        return None


__all__ = ["PanelAlerts"]
