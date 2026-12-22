"""Dock-widget wrappers for the dashboard.

Each panel is a :class:`QDockWidget` whose **title bar widget** is a
:class:`PanelHeaderBar` (LED + title + start/stop/restart + conn/COM badges +
pop-out / close glyphs).

Bodies are lazy: the dock starts with a :class:`PlaceholderBody` and the
real widget is built by :meth:`realize_body`, which the dashboard calls when
the panel first becomes visible (or eagerly for in-process servers).

Pop-out support: :meth:`detach_for_popout` hands the header and body to an
independent :class:`~waxx.util.dashboard.panel_window.PanelWindow` and
leaves the dock hidden with placeholders; :meth:`reattach` puts them back.
"""

from __future__ import annotations

import logging
import threading
import time
import traceback
from typing import Callable, Optional

from PyQt6.QtCore import QEvent, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import QDockWidget, QFrame, QLabel, QVBoxLayout, QWidget

from waxx.util.dashboard import theme
from waxx.util.dashboard.embed_helpers import lint_panel
from waxx.util.dashboard.panel_header import PanelHeaderBar
from waxx.util.dashboard.placeholder_body import PlaceholderBody
from waxx.util.dashboard.whats_this import enable_right_click_help, set_help
from waxx.util.dashboard.widgets import ErrorBodyWidget

# Body factories and the dashboard's background import warmer take turns.
# Two threads importing the same package concurrently can deadlock in
# CPython's per-module import locks (one holds ``pkg`` and wants ``pkg.sub``,
# the other holds ``pkg.sub`` and is importing ``pkg`` first) -- seen as
# ``_DeadlockError`` on ``waxx.control.artiq.dummy_core`` when Device Control
# was built while its warm imports (kexp.config.dac_id / dds_id) ran.
IMPORT_LOCK = threading.RLock()


_LOG = logging.getLogger("waxx.dashboard.panel")


def _body_frame_css(active: bool) -> str:
    border = theme.ACCENT if active else theme.BORDER
    return (
        "QFrame#PanelBodyFrame {"
        f" border-left: 1px solid {border};"
        f" border-right: 1px solid {border};"
        f" border-bottom: 1px solid {border};"
        " border-top: none;"
        " border-bottom-left-radius: 3px;"
        " border-bottom-right-radius: 3px;"
        " background: transparent; }"
    )


class _FindOutline(QWidget):
    """A bold accent outline drawn over a whole panel (header + body) after
    Find / Bring to front.  Ignores the mouse; follows its host's size."""

    WIDTH = 4

    def __init__(self, host: QWidget):
        super().__init__(host)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.alpha = 0
        self._host = None
        self.attach(host)

    def attach(self, host: QWidget) -> None:
        if self._host is host:
            return
        if self._host is not None:
            try:
                self._host.removeEventFilter(self)
            except RuntimeError:
                pass
        self._host = host
        self.setParent(host)
        host.installEventFilter(self)
        self.setGeometry(host.rect())

    def set_alpha(self, alpha: int) -> None:
        alpha = max(0, min(255, int(alpha)))
        if alpha != self.alpha:
            self.alpha = alpha
            self.update()

    def eventFilter(self, obj, ev):  # noqa: N802 - Qt API
        if obj is self._host and ev.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self.setGeometry(self._host.rect())
            self.raise_()
        return False

    def paintEvent(self, _ev):  # noqa: N802 - Qt API
        if self.alpha <= 0:
            return
        color = QColor(theme.ACCENT)
        color.setAlpha(self.alpha)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(QPen(color, self.WIDTH))
        p.setBrush(Qt.BrushStyle.NoBrush)
        half = self.WIDTH / 2
        p.drawRoundedRect(QRectF(self.rect()).adjusted(half, half, -half, -half), 4, 4)
        p.end()


class _PanelDockBase(QDockWidget):
    """Common machinery for server + client dock panels."""

    #: Emitted after the real body has been constructed (or an ErrorBodyWidget swapped in).
    body_realized = pyqtSignal(object)  # the panel
    #: The body's alert (why the panel flashes red), "" when it is over.
    alert_changed = pyqtSignal(str)

    def __init__(
        self,
        panel_id: str,
        label: str,
        body_factory: Optional[Callable[[], QWidget]],
        *,
        com_label: Optional[str] = None,
        is_server: bool = False,
        icon: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(label, parent)
        self.setObjectName(f"PanelDock::{panel_id}")
        self.panel_id = panel_id
        self.label = label
        self.icon = icon
        self._body_factory = body_factory
        self._active = False
        self._alert = ""
        # Allow shrinking; embedded GUIs sometimes carry oversized minimums.
        self.setMinimumSize(0, 0)
        # The header carries its own close glyph.  Not floatable: a header drag
        # only rearranges the dock; a panel leaves the dashboard into a real
        # window (PanelWindow) by its pop-out button alone.
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        # Body slot - the only widget the dock holds.  Starts as a placeholder
        # so the dashboard renders before any factory runs.  A QFrame with a
        # unique object name so a per-instance stylesheet draws a persistent
        # border (Qt drops dock chrome QSS as soon as the panel is tabified,
        # floated, or restored from saved state).
        self._body_slot = QFrame(self)
        self._body_slot.setObjectName("PanelBodyFrame")
        self._body_slot.setFrameShape(QFrame.Shape.NoFrame)
        self._body_slot.setStyleSheet(_body_frame_css(False))
        self._body_slot.setMinimumSize(0, 0)
        body_layout = QVBoxLayout(self._body_slot)
        body_layout.setContentsMargins(1, 1, 1, 1)
        body_layout.setSpacing(0)
        self._placeholder = PlaceholderBody("Initializing", parent=self._body_slot)
        body_layout.addWidget(self._placeholder)
        enable_right_click_help(self._body_slot)
        self.setWidget(self._body_slot)

        self._header = PanelHeaderBar(
            label, is_server=is_server, com_label=com_label, icon=icon,
        )
        self.setTitleBarWidget(self._header)
        self._header.close_clicked.connect(self.close)
        self._body_widget: Optional[QWidget] = None
        self._popped_out = False
        # Bring-to-front outline: blinks, holds, then fades (see flash()).
        self._outline: Optional[_FindOutline] = None
        self._flash_started = 0.0
        self._flash_timer = QTimer(self)
        self._flash_timer.setInterval(self.FLASH_TICK_MS)
        self._flash_timer.timeout.connect(self._flash_step)

    # ------------------------------------------------------------------
    # Lazy body construction
    # ------------------------------------------------------------------

    def is_realized(self) -> bool:
        return self._body_widget is not None

    def has_body_factory(self) -> bool:
        return self._body_factory is not None

    def realize_body(self) -> None:
        """Replace the placeholder with the real body widget.

        Any factory exception surfaces as an :class:`ErrorBodyWidget` rather
        than propagating.  Idempotent.
        """
        if self._body_widget is not None or self._body_factory is None:
            return
        try:
            with IMPORT_LOCK:
                widget = self._body_factory()
            if widget is None:
                raise RuntimeError(f"body_factory for '{self.panel_id}' returned None")
        except Exception as exc:
            _LOG.error("Panel %s body_factory failed", self.panel_id, exc_info=True)
            widget = ErrorBodyWidget(self.panel_id, exc, traceback.format_exc())
            widget.retry_requested.connect(self._retry_body)

        old_layout = self._body_slot.layout()
        if old_layout is not None:
            while old_layout.count():
                item = old_layout.takeAt(0)
                w = item.widget()
                if w is not None:
                    w.setParent(None)
                    w.deleteLater()
        widget.setMinimumSize(0, 0)
        old_layout.addWidget(widget)
        self._body_widget = widget
        for warn in lint_panel(widget, self.panel_id):
            _LOG.warning(warn)
        body_alert = getattr(widget, "alert_changed", None)
        if body_alert is not None:
            body_alert.connect(self._set_alert)
            self._set_alert(widget.alert())
        self.body_realized.emit(self)

    def _retry_body(self) -> None:
        self._body_widget = None
        self.realize_body()

    def body_widget(self) -> Optional[QWidget]:
        return self._body_widget

    def header(self) -> PanelHeaderBar:
        return self._header

    def set_help(self, text: str, colors: str = "", server: str = "") -> None:
        """What this panel is: shown by the header's "?", and for anything in
        the panel that has no text of its own.  *server*: what its server
        does, for the header's Server menu."""
        self._header.set_server_help(server)
        self._header.set_help(text, colors)
        set_help(self._body_slot, text, title=self.label, colors=colors)

    def alert(self) -> str:
        """Why the panel flashes red (see ``panel_alerts``); "" when it does not."""
        return self._alert

    def _set_alert(self, reason: str) -> None:
        if reason != self._alert:
            self._alert = reason
            self._header.set_alert_reason(reason)
            self.alert_changed.emit(reason)

    # ------------------------------------------------------------------
    # Focus accent
    # ------------------------------------------------------------------

    #: Bring-to-front outline: a bold outline blinks this many times (on /
    #: off this long each), stays, and fades out over the last FLASH_FADE_MS
    #: of FLASH_TOTAL_MS.
    FLASH_BLINKS = 3
    FLASH_BLINK_MS = 220
    FLASH_TOTAL_MS = 15000
    FLASH_FADE_MS = 1500
    FLASH_TICK_MS = 40

    def set_active(self, active: bool) -> None:
        active = bool(active)
        if active == self._active:
            return
        self._active = active
        self._body_slot.setStyleSheet(_body_frame_css(active))
        self._header.set_active(active)

    def flash(self) -> None:
        """Draw a bold outline round the panel so the eye finds it (Find
        panel, Bring to front): it blinks FLASH_BLINKS times, stays, and fades
        out FLASH_TOTAL_MS after it started.  Again while showing restarts it."""
        host = self._header.parentWidget() or self   # the dock, or a pop-out window's frame
        if self._outline is None:
            self._outline = _FindOutline(host)
            # A pop-out window's frame takes it along when the window closes.
            self._outline.destroyed.connect(self._on_outline_destroyed)
        else:
            self._outline.attach(host)
        self._outline.setGeometry(host.rect())
        self._outline.show()
        self._outline.raise_()
        self._flash_started = time.monotonic()
        self._flash_step()
        self._flash_timer.start()

    def _on_outline_destroyed(self, *_a) -> None:
        self._outline = None
        self._flash_timer.stop()

    def is_flashing(self) -> bool:
        return self._flash_timer.isActive()

    def outline_alpha(self) -> int:
        """The outline's opacity now, 0..255 (0 when none is shown)."""
        if self._outline is None or self._outline.isHidden():
            return 0
        return self._outline.alpha

    def _flash_alpha(self, t_ms: float) -> Optional[int]:
        """Outline opacity *t_ms* after the start; None once it is over."""
        blink_end = 2 * self.FLASH_BLINKS * self.FLASH_BLINK_MS
        if t_ms < blink_end:
            return 255 if int(t_ms // self.FLASH_BLINK_MS) % 2 == 0 else 0
        fade_start = self.FLASH_TOTAL_MS - self.FLASH_FADE_MS
        if t_ms < fade_start:
            return 255
        if t_ms < self.FLASH_TOTAL_MS:
            return int(255 * (self.FLASH_TOTAL_MS - t_ms) / max(1, self.FLASH_FADE_MS))
        return None

    def _flash_step(self) -> None:
        if self._outline is None:
            self._flash_timer.stop()
            return
        alpha = self._flash_alpha((time.monotonic() - self._flash_started) * 1000.0)
        if alpha is None:
            self._flash_timer.stop()
            self._outline.set_alpha(0)
            self._outline.hide()
            return
        self._outline.set_alpha(alpha)

    # ------------------------------------------------------------------
    # Pop-out support
    # ------------------------------------------------------------------

    def is_popped_out(self) -> bool:
        return self._popped_out

    def detach_for_popout(self) -> tuple[PanelHeaderBar, QFrame]:
        """Hand the header + body to a pop-out window; leave placeholders here.

        The dock is hidden by the caller.  Returns ``(header, body_slot)``.
        """
        if self._popped_out:
            return self._header, self._body_slot
        self._popped_out = True
        # Placeholder title bar so Qt keeps treating this as a custom-titled dock.
        stub_title = QLabel(f"{self.label} (popped out)", self)
        stub_title.setStyleSheet(f"QLabel {{ color: {theme.FG_MUTED}; padding: 2px 6px; }}")
        self.setTitleBarWidget(stub_title)
        stub_body = QLabel("Popped out — use the Panels menu to bring it back.", self)
        stub_body.setAlignment(Qt.AlignmentFlag.AlignCenter)
        stub_body.setStyleSheet(f"QLabel {{ color: {theme.FG_MUTED}; }}")
        self.setWidget(stub_body)
        self._body_slot.setParent(None)
        self._header.setParent(None)
        return self._header, self._body_slot

    def reattach(self) -> None:
        """Take the header + body back from the pop-out window."""
        if not self._popped_out:
            return
        self._popped_out = False
        old_title = self.titleBarWidget()
        old_body = self.widget()
        self._header.setParent(self)
        self.setTitleBarWidget(self._header)
        self._body_slot.setParent(self)
        self.setWidget(self._body_slot)
        self._body_slot.show()
        self._header.show()
        for w in (old_title, old_body):
            if w is not None:
                w.setParent(None)
                w.deleteLater()


class ServerPanel(_PanelDockBase):
    """Dock panel for a supervised server."""

    def __init__(
        self,
        panel_id: str,
        label: str,
        body_factory: Optional[Callable[[], QWidget]],
        *,
        com_label: Optional[str] = None,
        icon: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(
            panel_id, label, body_factory,
            com_label=com_label,
            is_server=True,
            icon=icon,
            parent=parent,
        )


class ClientPanel(_PanelDockBase):
    """Dock panel for a client tool (no Start/Stop)."""

    def __init__(
        self,
        panel_id: str,
        label: str,
        body_factory: Optional[Callable[[], QWidget]],
        *,
        com_label: Optional[str] = None,
        icon: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(
            panel_id, label, body_factory,
            com_label=com_label,
            is_server=False,
            icon=icon,
            parent=parent,
        )


__all__ = ["ServerPanel", "ClientPanel"]
