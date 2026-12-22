"""Reusable Qt widgets for the kexp dashboard framework.

Small widgets that several panels reuse:

* :class:`ComStatusButton` - red/yellow/green pill in panel headers for any
  server that owns a serial COM port; click toggles disconnect/reconnect.
* :class:`CollapsibleGroupBox` - drop-in replacement for ``QGroupBox`` whose
  contents can be collapsed via a chevron toggle, letting dashboard docks
  shrink to fit available screen real estate.
* :class:`ErrorBodyWidget` - red banner + traceback shown in place of a panel
  body when its ``body_factory`` raised (Threat 1 in plan).
* :class:`ElidedLabel` - one line of text that is cut with "…" when there is
  no room, instead of making the panel wider.
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from PyQt6.QtCore import QEvent, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QIcon

from waxx.util.dashboard import theme
from waxx.util.dashboard.restyle import set_style, set_tooltip
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)


# Match the ComLink / SerialConnection status strings (kept as plain str to
# avoid Qt depending on either module).
_COM_STATUS_CONNECTED = "connected"
_COM_STATUS_CONNECTING = "connecting"
_COM_STATUS_DISCONNECTED = "disconnected"
_COM_STATUS_ERROR = "error"
_COM_STATUS_HELD = "held"

_COM_PALETTE = {
    _COM_STATUS_CONNECTED: (theme.OK, "white", "\u2713"),
    _COM_STATUS_CONNECTING: (theme.WARN, "white", "\u22ef"),
    _COM_STATUS_DISCONNECTED: (theme.OFF, "white", "\u00b7"),
    _COM_STATUS_ERROR: (theme.ERR, "white", "\u2717"),
    _COM_STATUS_HELD: (theme.HELD, "white", "\u23f8"),
}


class ElidedLabel(QLabel):
    """A one-line label that asks for the width of its text but can be squeezed
    to *min_width*; what does not fit ends in "…".  :meth:`text` is always the
    whole text.  The caller puts the whole text in the tooltip."""

    def __init__(self, text: str = "", parent: Optional[QWidget] = None, *, min_width: int = 40):
        super().__init__(parent)
        self._full = ""
        self._min_width = int(min_width)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # noqa: N802 - Qt API
        self._full = str(text)
        self._elide()
        self.updateGeometry()

    def text(self) -> str:
        return self._full

    def _full_width(self) -> int:
        return self.fontMetrics().horizontalAdvance(self._full) + 2 * self.margin() + 2

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(self._full_width(), super().sizeHint().height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt API
        return QSize(min(self._min_width, self._full_width()), super().minimumSizeHint().height())

    def _elide(self) -> None:
        shown = self.fontMetrics().elidedText(self._full, Qt.TextElideMode.ElideRight,
                                              self.contentsRect().width() - 2 * self.margin())
        if shown != super().text():
            super().setText(shown)

    def resizeEvent(self, ev) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        self._elide()

    def changeEvent(self, ev) -> None:  # noqa: N802 - Qt API
        super().changeEvent(ev)
        if ev.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._elide()
            self.updateGeometry()


class ComStatusButton(QToolButton):
    """Clickable pill showing serial-port connection status.

    The button is *driven* by the panel's snapshot poller via
    :meth:`set_status`.  Clicking emits :attr:`disconnect_requested` (when
    currently connected: the server closes the port and holds it closed, no
    auto-reconnect, until the next click) or :attr:`reconnect_requested`
    (when held, disconnected or in error: release the hold and connect now).

    Click is debounced for ``debounce_ms`` after every emit to prevent rapid
    toggle storms (e.g. accidental double-clicks).  The button is non-clickable
    in the ``connecting`` state.
    """

    disconnect_requested = pyqtSignal()
    reconnect_requested = pyqtSignal()

    def __init__(
        self,
        label: str = "COM",
        debounce_ms: int = 1000,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._label = label
        self._status = _COM_STATUS_DISCONNECTED
        self._tooltip_detail = ""
        self._debounce_ms = int(debounce_ms)
        self._debounce_active = False

        self.setAutoRaise(False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.clicked.connect(self._on_clicked)
        self._apply_style()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def set_status(
        self,
        status: str,
        *,
        port: Optional[str] = None,
        detail: str = "",
    ) -> None:
        """Update status from snapshot.

        Parameters
        ----------
        status:
            One of ``"connected"``, ``"connecting"``, ``"disconnected"``,
            ``"error"``, ``"held"``.
        port:
            Optional port name to use as the button label.
        detail:
            Tooltip detail text (baud, latency, last error).
        """
        if status not in _COM_PALETTE:
            status = _COM_STATUS_ERROR
        self._status = status
        if port:
            self._label = port
        self._tooltip_detail = detail
        self._apply_style()

    def status(self) -> str:
        return self._status

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _apply_style(self) -> None:
        # Called on every snapshot (1 Hz per panel): only touch what changed,
        # since setStyleSheet re-polishes the widget even for the same text.
        bg, fg, glyph = _COM_PALETTE[self._status]
        self.setText(f"{self._label} {glyph}")
        set_style(self,
            "QToolButton {"
            f" background-color: {bg};"
            f" color: {fg};"
            " border: none;"
            " border-radius: 8px;"
            " padding: 2px 8px;"
            " font-weight: 600;"
            " font-size: 11px;"
            "}"
            f"QToolButton:disabled {{ background-color: {theme.FG_DISABLED}; }}"
            "QToolButton:hover { padding: 2px 9px; }"
        )
        tip = f"{self._label} - {self._status}"
        if self._status == _COM_STATUS_HELD:
            tip += " (disconnected by hand: nothing reconnects it; click to reconnect)"
        if self._tooltip_detail:
            tip = f"{tip}\n{self._tooltip_detail}"
        set_tooltip(self, tip)
        # Connecting state ignores clicks.
        enabled = self._status != _COM_STATUS_CONNECTING and not self._debounce_active
        if self.isEnabled() != enabled:
            self.setEnabled(enabled)

    def _on_clicked(self) -> None:
        if self._debounce_active:
            return
        if self._status == _COM_STATUS_CONNECTED:
            reply = QMessageBox.question(
                self,
                "Disconnect COM port?",
                f"Disconnect {self._label}?\n"
                "The server closes the port and keeps it closed: nothing reconnects "
                "it until you click here again.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
            self.disconnect_requested.emit()
        else:
            # held, disconnected or error: release any hold and connect now
            self.reconnect_requested.emit()

        self._debounce_active = True
        self._apply_style()
        QTimer.singleShot(self._debounce_ms, self._end_debounce)

    def _end_debounce(self) -> None:
        self._debounce_active = False
        self._apply_style()


class CollapsibleGroupBox(QWidget):
    """A QGroupBox-like container whose contents can be collapsed.

    Use in place of ``QGroupBox`` for any section of a panel that is rarely
    touched, so the user can shrink the dock to just the essentials.  The
    title bar shows a chevron (\u25b8 / \u25be) that toggles the body.
    """

    toggled = pyqtSignal(bool)  # True when expanded

    def __init__(
        self,
        title: str = "",
        *,
        expanded: bool = True,
        scrollable: bool = False,
        max_expanded_height: int = 240,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        self._expanded = bool(expanded)
        self._scrollable = bool(scrollable)
        self._max_expanded_height = int(max_expanded_height)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        self._toggle = QToolButton(self)
        self._toggle.setText(title)
        self._toggle.setCheckable(True)
        self._toggle.setChecked(self._expanded)
        self._toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self._toggle.setArrowType(
            Qt.ArrowType.DownArrow if self._expanded else Qt.ArrowType.RightArrow
        )
        self._toggle.setStyleSheet(
            "QToolButton { border: none; font-weight: 600; padding: 2px 4px; }"
        )
        self._toggle.clicked.connect(self._on_toggle)
        outer.addWidget(self._toggle)

        self._content = QFrame(self)
        self._content.setFrameShape(QFrame.Shape.NoFrame)
        self._content_layout = QVBoxLayout(self._content)
        self._content_layout.setContentsMargins(8, 0, 4, 4)

        if self._scrollable:
            # Wrap the content in a QScrollArea so expanding the box does
            # not push the parent panel taller than ``max_expanded_height``.
            self._scroll: Optional[QScrollArea] = QScrollArea(self)
            self._scroll.setWidgetResizable(True)
            self._scroll.setFrameShape(QFrame.Shape.NoFrame)
            self._scroll.setHorizontalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAlwaysOff
            )
            self._scroll.setVerticalScrollBarPolicy(
                Qt.ScrollBarPolicy.ScrollBarAsNeeded
            )
            self._scroll.setMaximumHeight(self._max_expanded_height)
            self._scroll.setWidget(self._content)
            outer.addWidget(self._scroll)
            self._scroll.setVisible(self._expanded)
        else:
            self._scroll = None
            outer.addWidget(self._content)
            self._content.setVisible(self._expanded)

    def setContentLayout(self, layout) -> None:  # noqa: N802 - Qt-style
        """Replace the content layout with a caller-provided layout."""
        # Re-parent any existing children safely.
        old = self._content.layout()
        if old is not None:
            QWidget().setLayout(old)
        self._content.setLayout(layout)
        self._content_layout = layout

    def addWidget(self, w: QWidget) -> None:  # noqa: N802 - Qt-style
        self._content_layout.addWidget(w)

    def isExpanded(self) -> bool:  # noqa: N802
        return self._expanded

    def setExpanded(self, expanded: bool) -> None:  # noqa: N802
        if expanded == self._expanded:
            return
        self._expanded = bool(expanded)
        self._toggle.setChecked(self._expanded)
        self._toggle.setArrowType(
            Qt.ArrowType.DownArrow if self._expanded else Qt.ArrowType.RightArrow
        )
        if self._scroll is not None:
            self._scroll.setVisible(self._expanded)
        else:
            self._content.setVisible(self._expanded)
        self.toggled.emit(self._expanded)

    def _on_toggle(self) -> None:
        self.setExpanded(self._toggle.isChecked())


class ErrorBodyWidget(QWidget):
    """Fallback body shown when a panel's ``body_factory`` raised.

    Displays a red banner, the exception type + message, an expandable
    traceback view, and a Retry button.  Construction never raises; this
    widget is the last line of defense against startup failures.
    """

    retry_requested = pyqtSignal()

    def __init__(
        self,
        panel_id: str,
        exception: BaseException,
        traceback_text: str,
        *,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        header = QLabel(
            f"<b>Panel '{panel_id}' failed to load.</b><br>"
            f"<span style='color:{theme.ERR}'>{type(exception).__name__}: {exception}</span>"
        )
        header.setWordWrap(True)
        header.setStyleSheet(
            f"QLabel {{ background-color: #3a1f1f; color: {theme.FG}; padding: 6px; border: 1px solid {theme.ERR}; border-radius: 4px; }}"
        )
        layout.addWidget(header)

        tb_view = QPlainTextEdit(self)
        tb_view.setReadOnly(True)
        tb_view.setPlainText(traceback_text)
        tb_view.setStyleSheet(f"QPlainTextEdit {{ font-family: Consolas, monospace; font-size: 10px; background: {theme.BG_SUNKEN}; color: {theme.FG}; }}")
        layout.addWidget(tb_view, 1)

        retry = QPushButton("Retry", self)
        retry.clicked.connect(self.retry_requested.emit)
        layout.addWidget(retry)


__all__ = [
    "ComStatusButton",
    "CollapsibleGroupBox",
    "ErrorBodyWidget",
]
