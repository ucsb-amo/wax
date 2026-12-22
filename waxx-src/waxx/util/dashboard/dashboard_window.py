"""Dashboard main window: lays out panels, persists layout, hosts pop-outs.

The same window class is used for both the server and client dashboards;
the difference is just which panels are added.

Features
--------
* Default layout honours each panel's ``placement`` / ``tab_group``: "tab"
  panels sharing a group in one area are stacked, everything else gets its
  own dock split from its neighbours.  ``Reset to default layout`` re-applies
  that live.
* QSettings layout persistence (per-host key): the working layout is saved
  one second after any change (dock move, splitter drag, dock or window
  resize / move, show / hide, pop-out) as well as at close, and the next
  launch opens to it, with a screen-bounds clamp on restore.
* Named layouts (:mod:`layout_store`) chosen from the toolbar dropdown
  (:mod:`layout_picker`): + / - add and delete, and each saved entry has
  rename / save-over / delete buttons.  Applying one makes it the working
  layout; later changes are remembered and flagged with a dot.
* Lazy body realization: a panel's body is built when the panel first
  becomes visible (eager for in-process servers), with a progress line in
  the status bar; heavy imports can be warmed on a background thread.
* Pop-out: any panel can move into an independent top-level window with
  its own taskbar button (:mod:`panel_window`); popped-out panels are
  remembered and restored on the next launch.
* Find panel (Ctrl+F, Ctrl+Shift+F, toolbar Find): a search popup that
  brings the chosen panel to the front (:mod:`panel_finder`).  "Bring to
  front" submenus in the Panels menu and the right-click menu do the same:
  show the panel if closed, raise its tab or its pop-out window, focus it
  and blink a bold outline round it (fades after 15 s).
* Panels menu (Ctrl+1..9 raises), Layout menu, live Servers menu, Tools
  menu + toolbar (Logs, Errors, layout dropdown), Log dock, persistent
  status-bar summary (running / crashed / idle counts, data dir, host, log).
* Close: graceful shutdown requests fan out to every server, COM servers
  are watched in a modal until their ports are released, survivors are
  hard-killed with a single taskkill.
* Remote close (:meth:`DashboardMainWindow.enable_remote_control`, the
  ``kdash`` CLI): the same close, asked for from another PC
  (:mod:`remote_control`).

The window is intentionally permissive: no panel construction is allowed to
block startup.  All errors land in their panel's ErrorBodyWidget plus the
shared log file.
"""

from __future__ import annotations

import importlib
import json
import logging
import os
import platform
import threading
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable, Optional

from PyQt6.QtCore import QByteArray, QEvent, QPoint, QPointF, QRectF, QSettings, Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QKeySequence,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QRegion,
)
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QStatusBar,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from waxx.util.dashboard import layout_solver, theme, whats_this
from waxx.util.dashboard.layout_picker import LayoutPicker
from waxx.util.dashboard.layout_store import DEFAULT_NAME, LayoutSnapshot, LayoutStore
from waxx.util.dashboard.logging_setup import active_log_dir, pop_boot_warnings
from waxx.util.dashboard.network_load import NetworkLoadButton
from waxx.util.dashboard.panel_alerts import PanelAlerts
from waxx.util.dashboard.panel_container import IMPORT_LOCK, ClientPanel, ServerPanel, _PanelDockBase
from waxx.util.dashboard.panel_finder import PanelEntry, PanelFinder
from waxx.util.dashboard.panel_window import PanelWindow
from waxx.util.dashboard.server_supervisor import SupervisorState, shutdown_all
from waxx.util.dashboard.whats_this import set_help


_LOG = logging.getLogger("waxx.dashboard.window")

_DEFAULT_ORG = "waxx"

_AREA_MAP = {
    "left": Qt.DockWidgetArea.LeftDockWidgetArea,
    "right": Qt.DockWidgetArea.RightDockWidgetArea,
    "top": Qt.DockWidgetArea.TopDockWidgetArea,
    "bottom": Qt.DockWidgetArea.BottomDockWidgetArea,
}

_QWIDGETSIZE_MAX = 16777215


# ---------------------------------------------------------------------------
# Icons
# ---------------------------------------------------------------------------

def _make_satellite_dish_icon(size: int = 64) -> QIcon:
    """Rotating radar-style dish on a tripod with a sweep arc."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fg = QColor(220, 220, 220)
        accent = QColor(120, 220, 140)
        pen = QPen(fg, max(1.0, size * 0.055))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        base_y = size * 0.92
        apex = QPointF(size * 0.50, size * 0.62)
        p.drawLine(apex, QPointF(size * 0.25, base_y))
        p.drawLine(apex, QPointF(size * 0.50, base_y))
        p.drawLine(apex, QPointF(size * 0.75, base_y))
        hub = QPointF(size * 0.50, size * 0.48)
        p.drawLine(apex, hub)
        p.save()
        p.translate(hub)
        p.rotate(-18.0)
        dish_w = size * 0.78
        dish_h = size * 0.16
        dish_rect = QRectF(-dish_w / 2, -dish_h / 2, dish_w, dish_h)
        p.setBrush(QBrush(QColor(90, 90, 90)))
        p.setPen(QPen(fg, max(1.0, size * 0.045)))
        p.drawEllipse(dish_rect)
        p.drawLine(QPointF(-dish_w / 2, 0.0), QPointF(dish_w / 2, 0.0))
        p.restore()
        sweep_pen = QPen(accent, max(1.0, size * 0.05))
        sweep_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(sweep_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        for r_frac in (0.18, 0.28, 0.38):
            r = size * r_frac
            p.drawArc(QRectF(hub.x() - r, hub.y() - r, 2 * r, 2 * r), 30 * 16, 120 * 16)
    finally:
        p.end()
    return QIcon(pm)


def _make_remote_icon(size: int = 64) -> QIcon:
    """Hand-held remote with an IR beam."""
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    try:
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        fg = QColor(220, 220, 220)
        accent = QColor(255, 200, 90)
        p.save()
        p.translate(size * 0.50, size * 0.55)
        p.rotate(-20.0)
        body_w = size * 0.36
        body_h = size * 0.72
        body_rect = QRectF(-body_w / 2, -body_h / 2, body_w, body_h)
        p.setPen(QPen(fg, max(1.0, size * 0.05)))
        p.setBrush(QBrush(QColor(70, 70, 70)))
        p.drawRoundedRect(body_rect, size * 0.07, size * 0.07)
        p.setBrush(QBrush(accent))
        p.setPen(QPen(accent.darker(150), max(1.0, size * 0.03)))
        p.drawEllipse(QPointF(0.0, -body_h / 2 + size * 0.06), size * 0.045, size * 0.045)
        screen_rect = QRectF(-body_w / 2 + size * 0.06, -body_h / 2 + size * 0.14,
                             body_w - size * 0.12, size * 0.14)
        p.setBrush(QBrush(QColor(120, 200, 255)))
        p.setPen(QPen(QColor(120, 200, 255).darker(150), max(1.0, size * 0.025)))
        p.drawRoundedRect(screen_rect, size * 0.02, size * 0.02)
        p.setBrush(QBrush(fg))
        p.setPen(Qt.PenStyle.NoPen)
        btn_r = size * 0.035
        y0 = -body_h / 2 + size * 0.36
        dx = body_w * 0.25
        dy = size * 0.10
        for row in range(3):
            for col in (-1, 1):
                p.drawEllipse(QPointF(col * dx, y0 + row * dy), btn_r, btn_r)
        p.restore()
        beam_pen = QPen(accent, max(1.0, size * 0.05))
        beam_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(beam_pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        origin = QPointF(size * 0.72, size * 0.22)
        for r_frac in (0.10, 0.18, 0.26):
            r = size * r_frac
            p.drawArc(QRectF(origin.x() - r, origin.y() - r, 2 * r, 2 * r), 200 * 16, 80 * 16)
    finally:
        p.end()
    return QIcon(pm)


def dashboard_icon(kind: str) -> QIcon:
    """Return the standard dashboard icon for ``kind`` ('server' or 'client')."""
    return _make_satellite_dish_icon() if kind == "server" else _make_remote_icon()


# Backwards-compatible alias; the palette + QSS now live in ``theme``.
_apply_dark_theme = theme.apply_dark_theme


# ---------------------------------------------------------------------------
# Placement description
# ---------------------------------------------------------------------------

@dataclass
class PanelPlacement:
    """Where a panel goes in the default layout."""

    panel: _PanelDockBase
    area: str = "right"
    placement: str = "dock"      # "dock" | "tab"
    tab_group: str = "main"
    default_visible: bool = True
    realize_eagerly: bool = False
    warm_imports: tuple[str, ...] = ()

    @classmethod
    def coerce(cls, item) -> "PanelPlacement":
        if isinstance(item, PanelPlacement):
            return item
        if len(item) == 2:
            panel, area = item
            return cls(panel, area)
        if len(item) == 3:
            panel, area, _page = item   # page (multi-page mode) is retired
            return cls(panel, area)
        if len(item) == 5:
            panel, area, _page, placement, tab_group = item
            return cls(panel, area, placement or "dock", tab_group or "main")
        raise ValueError("panels entries must be PanelPlacement or (panel, area[, page[, placement, tab_group]])")


class _ImportWarmer(QThread):
    """Import modules on a background thread so the main-thread factories find them cached."""

    progress = pyqtSignal(str)

    def __init__(self, modules: list[str], parent=None):
        super().__init__(parent)
        self._modules = list(dict.fromkeys(modules))

    def run(self) -> None:
        for name in self._modules:
            if self.isInterruptionRequested():
                return
            try:
                with IMPORT_LOCK:   # take turns with body factories (see IMPORT_LOCK)
                    importlib.import_module(name)
                self.progress.emit(name)
            except Exception as exc:  # noqa: BLE001
                _LOG.debug("warm import of %s failed: %r", name, exc)


class _DataDirProbe(QThread):
    """Cheap existence check of the shared data dir, off the GUI thread."""

    result = pyqtSignal(object)  # True / False / None

    def run(self) -> None:
        try:
            from waxx.util.dashboard import data_dir_guard  # noqa: PLC0415
            self.result.emit(data_dir_guard.data_dir_present())
        except Exception:
            self.result.emit(None)


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class _PanelAction(QAction):
    """A panel's show / close entry whose shortcut is offered to *on_shortcut*
    first; True from it means handled."""

    def __init__(self, text: str, parent, on_shortcut: Callable[[], bool]):
        super().__init__(text, parent)
        self._on_shortcut = on_shortcut

    def event(self, ev) -> bool:
        if ev.type() == QEvent.Type.Shortcut and self._on_shortcut():
            return True
        return super().event(ev)


class DashboardMainWindow(QMainWindow):
    """Shared main window for server + client dashboards.

    Parameters
    ----------
    kind:
        ``"server"`` or ``"client"`` (QSettings prefix + window title).
    title:
        Visible window title.
    panels:
        Iterable of :class:`PanelPlacement` (or legacy ``(panel, area)``
        tuples).  Declaration order is the default dock order.
    host_ip:
        Used for the per-host QSettings key.
    settings_org:
        QSettings organisation.
    app_id:
        Base AppUserModelID; popped-out windows get ``<app_id>.<panel_id>``.
    """

    #: Delay between two body realizations at startup (ms).
    REALIZE_STAGGER_MS = 30
    #: From the end of the startup layout restore to the autostart (ms).
    AUTOSTART_SETTLE_MS = 500

    #: A remote close handed from the control thread to the GUI thread.
    _remote_close_posted = pyqtSignal(object)
    #: How long a remote close waits for the GUI thread to take it (s).
    REMOTE_ACK_TIMEOUT_S = 5.0
    #: A remote kill ends the process within this, whatever blocks (s).
    KILL_WATCHDOG_S = 10.0     # past taskkill's own 5 s limit

    def __init__(
        self,
        kind: str,
        title: str,
        panels: Iterable,
        *,
        host_ip: Optional[str] = None,
        settings_org: str = _DEFAULT_ORG,
        app_id: Optional[str] = None,
        parent: Optional[QWidget] = None,
    ):
        super().__init__(parent)
        _app = QApplication.instance()
        if _app is not None:
            theme.apply_dark_theme(_app)
        self._kind = kind
        self._host_ip = host_ip or "unknown"
        self._app_id = app_id or f"waxx.{kind}Dashboard"
        self.setWindowTitle(title)
        _icon = dashboard_icon(kind)
        self.setWindowIcon(_icon)
        if _app is not None:
            try:
                _app.setWindowIcon(_icon)
            except Exception:
                pass
        self.setDockNestingEnabled(True)
        self.setAnimated(False)
        self.setObjectName(f"DashboardMainWindow::{kind}")
        self.setDockOptions(
            QMainWindow.DockOption.AllowNestedDocks | QMainWindow.DockOption.AllowTabbedDocks
        )

        # Central widget: an empty strip so the docks have something to anchor
        # on and can take the whole window.
        center = QWidget(self)
        center.setMinimumSize(0, 0)
        center.setMaximumSize(0, 0)
        self.setCentralWidget(center)

        self._placements: list[PanelPlacement] = [PanelPlacement.coerce(p) for p in panels]
        self._panels: list[_PanelDockBase] = [pl.panel for pl in self._placements]
        self._by_id: dict[str, _PanelDockBase] = {p.panel_id: p for p in self._panels}
        self._placement_of: dict[str, PanelPlacement] = {pl.panel.panel_id: pl for pl in self._placements}

        # Supervisors / links registered by the app.
        self._supervisors: dict[str, object] = {}
        self._supervisor_labels: dict[str, str] = {}
        self._com_ids: set[str] = set()
        self._links: list = []
        self._autostart_ids: list[str] = []
        self._log_panel = None
        self._panel_actions: dict[str, QAction] = {}
        self._finder: Optional[PanelFinder] = None

        # Remote control (enable_remote_control): the control port, the remote
        # close under way (its CloseProgress), and the status snapshot the
        # control thread reads (swapped whole on the GUI thread).
        self._control = None
        self._remote_close = None
        self._closing_now = False      # closeEvent is running (local or remote)
        self._started_at = time.time()
        self._remote_snapshot: dict = {"title": title, "servers": {}, "closing": False}
        self._remote_close_posted.connect(self._on_remote_close_posted,
                                          Qt.ConnectionType.QueuedConnection)

        # Pop-out bookkeeping.
        self._popped: dict[str, PanelWindow] = {}
        # Panels Qt left floating (a header drag dropped off every dock spot):
        # re-docked once the mouse button is released.
        self._floated: set[_PanelDockBase] = set()
        self._redock_timer = QTimer(self)
        self._redock_timer.setInterval(30)
        self._redock_timer.timeout.connect(self._redock_floated)

        # Layout bookkeeping.
        self._settings = QSettings(settings_org, "dashboard")
        self._last_loaded_layout: Optional[dict] = None
        self._layout_ready = False   # suppress dirty-saves during startup
        self._layout_save_timer = QTimer(self)
        self._layout_save_timer.setSingleShot(True)
        self._layout_save_timer.setInterval(1000)
        self._layout_save_timer.timeout.connect(self._save_layout)
        self._layouts = LayoutStore(self._settings, self._layout_group())
        # Moves / resizes before this monotonic time come from applying a
        # layout, not from the user, so they do not mark it modified.
        self._applying_until = 0.0
        self._reapply_state: Optional[QByteArray] = None
        self._press_state: Optional[bytes] = None
        self._auto_hints: dict = {}
        self._auto_stacks: list = []
        self._auto_report = ""
        self._auto_summary = ""
        # An auto-arrange in progress: the window size it solves for, the
        # solves it may still make, and whether its dock sizes are applied.
        self._auto_target: Optional[tuple[int, int]] = None
        self._auto_passes_left = 0
        self._auto_sized = False
        # The arrangement was made at startup, unasked: no dialogs, and keep
        # panels in their areas where that is nearly as good.
        self._auto_on_open = False
        # What the last layout change replaced (see _remember_for_undo).
        self._undo: Optional[dict] = None
        self._startup_note = ""     # shown once the startup panels are built
        self._close_window = None   # progress window while a close is under way
        # Panels that reach their real size only once their server answers
        # (the body has ``content_loaded() -> bool``) and have not yet.
        self._late_panels: dict[str, tuple[int, int]] = {}      # -> the size held for it
        self._user_changed_layout = False
        self._fitted_on_open = False
        self._late_timer = QTimer(self)
        self._late_timer.setSingleShot(True)
        self._late_timer.setInterval(300)
        self._late_timer.timeout.connect(self._on_late_panel_loaded)
        self._search_words: dict[str, str] = {}
        self._server_confirm: Optional[Callable[[QWidget, str, str], bool]] = None
        # Docks shown / hidden / moved: re-decide the central widget's height
        # policy once the burst of signals is over.
        self._center_policy_timer = QTimer(self)
        self._center_policy_timer.setSingleShot(True)
        self._center_policy_timer.setInterval(0)
        self._center_policy_timer.timeout.connect(self._update_center_policy)

        # Realization bookkeeping.
        self._realize_queue: deque[_PanelDockBase] = deque()
        self._realize_total = 0
        self._realize_done = 0
        self._startup_realization = True
        self._autostart_waiting = False      # due, but the layout is not up yet
        self._warmer: Optional[_ImportWarmer] = None

        self._build_status_bar()
        self._place_default_layout()
        for panel in self._panels:
            self._wire_panel(panel)
        self._alerts = PanelAlerts(self, self._panels)   # red flashing headers / tabs
        self._build_menu()
        self._build_toolbar()
        self._restore_layout()
        self._refresh_layout_picker()

        warnings = pop_boot_warnings()
        if warnings:
            self.statusBar().showMessage("; ".join(warnings)[:300], 10000)

        if _app is not None:
            _app.focusChanged.connect(self._on_focus_changed)

        # Realize after the window paints once.
        QTimer.singleShot(0, self._begin_realization)

    # ------------------------------------------------------------------
    # Registration API used by the apps
    # ------------------------------------------------------------------

    def register_supervisors(
        self,
        supervisors: dict[str, object],
        com_ids: "set[str] | None" = None,
        labels: "dict[str, str] | None" = None,
    ) -> None:
        """Register ``ServerSupervisor`` instances (stopped gracefully on close).

        ``com_ids`` lists the subset whose specs declared a ``com_label``;
        those are watched in a modal at close so serial ports release
        cleanly.  ``labels`` maps id -> human label for menus and the log.
        """
        self._supervisors.update(supervisors)
        if com_ids:
            self._com_ids.update(com_ids)
        if labels:
            self._supervisor_labels.update(labels)
        for sid, sup in supervisors.items():
            try:
                sup.state_changed.connect(lambda _s: self._refresh_counts())
                if self._log_panel is not None:
                    sup.log_line.connect(self._log_panel.make_appender(sid))
            except Exception:
                pass
        self._refresh_counts()

    def register_links(self, links: Iterable) -> None:
        """Register ``ServerLink`` objects so they are stopped at close."""
        self._links.extend(links)

    def set_search_words(self, words: dict[str, str]) -> None:
        """``{panel_id: "words"}`` that find a panel in Find panel besides its title."""
        self._search_words = dict(words or {})

    def set_server_confirm(self, confirm: Callable[[QWidget, str, str], bool]) -> None:
        """Asked before the Servers menu stops or restarts a live server:
        ``confirm(parent, server_id, action) -> bool`` ("stop" or "restart")."""
        self._server_confirm = confirm

    def set_autostart(self, ids: Iterable[str]) -> None:
        self._autostart_ids = list(ids)

    # ------------------------------------------------------------------
    # Remote control (kdash)
    # ------------------------------------------------------------------

    def enable_remote_control(self, *, busy_check=None, bind_host: Optional[str] = None,
                              advertise: bool = True) -> bool:
        """Open this dashboard's control port and advertise it
        (:mod:`waxx.util.dashboard.remote_control`) so ``kdash`` on any PC
        can list it and close it.  ``busy_check()`` -> None or the reason a
        close must be refused now (overridden by ``--force``).  ``bind_host``
        None: the address the beacon advertises (the lab adapter first), so
        the port is never open on another network.  Never raises: a dashboard
        that cannot open the port runs without it (logged), and returns False."""
        if self._control is not None:
            return True
        try:
            from waxx.util.dashboard.remote_control import DashboardControlServer  # noqa: PLC0415
            if bind_host is None:
                from beacon.discovery.server import NetServer  # noqa: PLC0415
                bind_host = NetServer._get_local_ip()
                if not bind_host:
                    _LOG.warning("remote control off: this PC has no network address to "
                                 "listen on; close this dashboard from its own window")
                    return False
            ctl = DashboardControlServer(
                self._kind, info=self._remote_info, on_close=self._post_remote_close,
                on_kill=self._kill_own_tree, busy_check=busy_check,
                bind_host=bind_host, advertise=advertise)
            ctl.start()
        except Exception:
            _LOG.exception("remote control could not start; this dashboard can only be "
                           "closed from its own window")
            return False
        self._control = ctl
        self._update_remote_snapshot()
        return True

    def _update_remote_snapshot(self) -> None:
        """GUI thread: the status the control thread reports (a new dict each
        time, so a reader never sees one half-written)."""
        servers = {}
        for sid, sup in self._supervisors.items():
            servers[sid] = getattr(getattr(sup, "state", None), "name", "?")
        self._remote_snapshot = {"title": self.windowTitle(), "servers": servers,
                                 "closing": self._remote_close is not None,
                                 "started": self._started_at}

    def _remote_info(self) -> dict:
        """Control thread: the latest snapshot."""
        snap = dict(self._remote_snapshot)
        snap["uptime_s"] = round(time.time() - self._started_at, 1)
        return snap

    def _post_remote_close(self, progress) -> Optional[str]:
        """Control thread: hand a remote close to the GUI thread and wait for
        it to be taken.  A frozen GUI thread is reported, and a close it takes
        up late is dropped (the requester was already told it failed)."""
        slot = {"lock": threading.Lock(), "taken": threading.Event(),
                "expired": False, "refusal": None, "progress": progress}
        self._remote_close_posted.emit(slot)
        t = float(self.REMOTE_ACK_TIMEOUT_S)
        if slot["taken"].wait(t):
            return slot["refusal"]
        with slot["lock"]:
            if slot["taken"].is_set():
                return slot["refusal"]
            slot["expired"] = True
        return (f"the dashboard window did not answer within {t:g} s (its GUI is frozen?); "
                "`kdash kill` stops it hard")

    def _on_remote_close_posted(self, slot: dict) -> None:
        """GUI thread: take a remote close (or refuse it) and start closing."""
        with slot["lock"]:
            if slot["expired"]:
                _LOG.warning("remote close from %s arrived after its requester gave up; "
                             "ignored", slot["progress"].by)
                return
            if self._remote_close is not None:
                slot["refusal"] = "this dashboard is already closing"
            elif self._closing_now:
                slot["refusal"] = ("this dashboard is being closed at its own PC (its COM "
                                   "dialog may be open there)")
            else:
                self._remote_close = slot["progress"]
            slot["taken"].set()
        if slot["refusal"] is None:
            self._update_remote_snapshot()
            try:
                self.statusBar().showMessage(
                    f"Closing: asked for remotely by {slot['progress'].by}", 0)
            except Exception:
                pass
            QTimer.singleShot(0, self.close)

    def _kill_own_tree(self, request: dict) -> None:
        """Control thread: hard-kill this process and every child (its
        servers), no graceful stop -- ``kdash kill`` for a frozen window.
        The children's trees first (``taskkill /T`` on this pid would count
        the taskkill process itself as a child), then this process."""
        # Whatever blocks below (a log handler's lock held by the frozen GUI
        # thread, a slow taskkill), the process ends within this.
        watchdog = threading.Timer(self.KILL_WATCHDOG_S, os._exit, (1,))
        watchdog.daemon = True
        watchdog.start()
        from waxx.util.dashboard.server_supervisor import _kill_pid_trees  # noqa: PLC0415
        try:
            import psutil  # noqa: PLC0415
            children = [c.pid for c in psutil.Process().children(recursive=False)]
        except Exception:
            children = []
            for sup in list(self._supervisors.values()):
                try:
                    children.append(int(sup.pid()))
                except Exception:
                    pass
        try:
            _LOG.critical("remote KILL by %s (force=%s): killing child process trees %s, "
                          "then this dashboard, with no graceful stop",
                          request.get("_who", "?"), bool(request.get("force")), children)
            if children:
                _kill_pid_trees(children)
        finally:
            os._exit(1)

    def attach_log_panel(self, log_panel) -> None:
        """Feed every registered supervisor's output into *log_panel*."""
        self._log_panel = log_panel
        for sid, sup in self._supervisors.items():
            try:
                sup.log_line.connect(log_panel.make_appender(sid))
            except Exception:
                pass

    def panel(self, panel_id: str) -> Optional[_PanelDockBase]:
        return self._by_id.get(panel_id)

    def schedule_autostart(self, delay_ms: int = 1200) -> None:
        """Start the autostart set after *delay_ms*.

        The delay lets the discovery registry collect a beacon round
        (servers advertise every 0.5 s) so an instance somebody launched by
        hand is detected and marked EXTERNAL instead of being double-started.

        Never before the startup layout restore is over: Qt can abort the
        process inside it, which would leave the servers behind.
        """
        QTimer.singleShot(int(delay_ms), self._autostart_when_ready)

    def _autostart_when_ready(self) -> None:
        if self._startup_realization:
            self._autostart_waiting = True
        else:
            self._startup_servers()

    def _startup_servers(self) -> None:
        """Take back what a dead dashboard left running, then autostart."""
        if self._closing_now:
            return
        for sid, sup in self._supervisors.items():
            try:
                sup.take_back()
            except Exception:
                _LOG.exception("take_back() failed for %s", sid)
        self._do_autostart()

    def _do_autostart(self) -> None:
        for sid in self._autostart_ids:
            sup = self._supervisors.get(sid)
            if sup is None:
                _LOG.warning("autostart: no supervisor for id=%s", sid)
                continue
            try:
                sup.start()
            except Exception:
                _LOG.exception("autostart: start() failed for %s", sid)

    # ------------------------------------------------------------------
    # Default layout
    # ------------------------------------------------------------------

    def _place_default_layout(self, placements: Optional[list[PanelPlacement]] = None) -> None:
        """Add every dock according to its placement spec.

        Per area, in declaration order: each "dock" panel and each distinct
        "tab" group becomes its own dock, split from the previous one in that
        area; members of a tab group are stacked onto the group's first
        panel.  *placements* (default: the declared ones) may name a subset
        of the panels; it then leaves visibility to the caller.
        """
        subset = placements is not None
        placements = self._placements if placements is None else placements
        for area_name in ("left", "right", "top", "bottom"):
            items = [pl for pl in placements if (pl.area if pl.area in _AREA_MAP else "right") == area_name]
            if not items:
                continue
            qarea = _AREA_MAP[area_name]
            group_first: dict[tuple, _PanelDockBase] = {}
            for pl in items:
                key = ("tab", pl.tab_group) if pl.placement == "tab" else ("dock", pl.panel.panel_id)
                first = group_first.get(key)
                if first is not None:
                    self.tabifyDockWidget(first, pl.panel)
                    continue
                # Successive addDockWidget() calls into one area stack the
                # docks (vertically for the side areas, horizontally for
                # top/bottom).  splitDockWidget() is deliberately not used:
                # splitting from a dock that is already tabified adds the new
                # dock to that tab stack instead of next to it.
                self.addDockWidget(qarea, pl.panel)
                group_first[key] = pl.panel
            # Raise the first member of every tab stack.
            for first in group_first.values():
                first.raise_()
        if subset:
            return
        for pl in self._placements:
            pl.panel.setVisible(pl.default_visible)
        self._update_center_policy()

    def _update_center_policy(self) -> None:
        """Let the empty central widget grow in height only while a left or
        right dock is on screen.

        The center row of a QMainWindow is the left area, the central widget
        and the right area.  With the central widget held at 0 x 0, Qt keeps
        that row at its minimum height and gives every spare pixel to the top
        and bottom areas, so side docks never get taller than their minimum
        (resizeDocks cannot change that).  Free in height, the row can take
        the height it is given -- but with no side dock shown it would be an
        empty gap, so then it stays 0 x 0.  Width stays 0 either way.
        """
        center = self.centralWidget()
        if center is None:
            return
        side_areas = (_AREA_MAP["left"], _AREA_MAP["right"])
        side = any(not p.isHidden() and not p.is_popped_out() and self.dockWidgetArea(p) in side_areas
                   for p in self._panels)
        want = _QWIDGETSIZE_MAX if side else 0
        if center.maximumHeight() != want:
            center.setMaximumSize(0, want)

    def _reset_to_default_layout(self) -> None:
        """Live re-application of the placement spec (no restart needed)."""
        self._applying_until = time.monotonic() + 1.0
        for pid in list(self._popped):
            self.return_panel(self._by_id[pid])
        for panel in self._panels:
            try:
                panel.setFloating(False)
                self.removeDockWidget(panel)
            except Exception:
                pass
        self._place_default_layout()
        for panel in self._panels:
            if not panel.isHidden():
                self._ensure_realized(panel)
        self._last_loaded_layout = None
        self._layouts.active = DEFAULT_NAME
        self._layouts.modified = False
        self._refresh_layout_picker()
        self._mark_layout_dirty()
        self.statusBar().showMessage("Layout reset to defaults", 3000)

    # ------------------------------------------------------------------
    # Auto-arrange (layout_solver)
    # ------------------------------------------------------------------

    #: Search budget of one auto-arrange (layouts tried, seconds).
    AUTO_ARRANGE_EVALS = 20000
    AUTO_ARRANGE_MAX_S = 3.0
    #: Headroom (px) the solver keeps on every dock's minimum width and height.
    #: Qt never lets a dock go below its minimum: a layout packed to the last
    #: pixel grows the window as soon as one body needs a little more.
    AUTO_ARRANGE_PAD = 12
    #: Solves per auto-arrange.  The first uses the size hints for bodies not
    #: built yet; if Qt then needs more than the target, one more uses what it
    #: measured.
    AUTO_ARRANGE_PASSES = 2

    def set_auto_layout_hints(self, hints: Optional[dict], stacks: Optional[Iterable[dict]] = None) -> None:
        """Per-panel ``{tier, family, min, pref, areas}`` for Layout -> Auto-arrange
        (see :mod:`layout_solver`).  Panels without an entry count as "status".

        *stacks*: which panels share a tab stack, ``[{"stack": [panel ids,
        raised first], "when": "always" | "cramped"}, ...]`` in order of
        preference; a bad table is logged and ignored.
        """
        self._auto_hints = dict(hints or {})
        try:
            self._auto_stacks = layout_solver.stacks_from_table(stacks)
        except Exception:
            _LOG.exception("auto-arrange: bad stack rules; none are used")
            self._auto_stacks = []

    def _dock_region_size(self) -> tuple[int, int]:
        """The width x height the dock areas share: the window less its menu
        bar, top / bottom toolbars and status bar."""
        w, h = self.width(), self.height()
        mb = self.menuBar()
        if mb is not None and mb.isVisible():
            h -= mb.height()
        for tb in self.findChildren(QToolBar):
            if tb.parent() is self and tb.isVisible():
                if self.toolBarArea(tb) in (Qt.ToolBarArea.TopToolBarArea, Qt.ToolBarArea.BottomToolBarArea):
                    h -= tb.height()
                else:
                    w -= tb.width()
        sb = self.statusBar()
        if sb is not None and sb.isVisible():
            h -= sb.height()
        return max(1, w), max(1, h)

    def _screen_client_limit(self) -> tuple[int, int]:
        """The largest client size this window can have and still be wholly on
        its screen (the available area less the window frame)."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return _QWIDGETSIZE_MAX, _QWIDGETSIZE_MAX
        avail = screen.availableGeometry()
        frame = self.frameGeometry()
        fw = max(0, frame.width() - self.width())
        fh = max(0, frame.height() - self.height())
        if self.isMaximized():
            # a maximized window's borders hang off the screen; only the title bar counts
            fh, fw = max(0, fh - fw), 0
        return max(1, avail.width() - fw), max(1, avail.height() - fh)

    def _auto_target_size(self) -> tuple[int, int]:
        """The window (client) size auto-arrange solves for: this window's,
        capped to the screen.

        The cap matters: a layout whose minimum sizes exceed the screen has
        already made Qt grow the window past it, and a layout solved for that
        grown size could not be shrunk back either.
        """
        lw, lh = self._screen_client_limit()
        return min(self.width(), lw), min(self.height(), lh)

    def _fit_window(self, width: int, height: int) -> bool:
        """Bring a window grown past (*width*, *height*) back to it; True if it changed."""
        if self.width() <= width and self.height() <= height:
            return False
        if self.isMaximized():
            # Grown past the screen while maximized: maximize again at the new minimum.
            self.showNormal()
            self.showMaximized()
        else:
            self.resize(min(self.width(), width), min(self.height(), height))
        return True

    def _auto_panels(self) -> list[layout_solver.PanelInfo]:
        """The panels docked and shown (popped-out and closed ones are left
        alone), with sizes from the hints raised to what Qt reports for every
        built panel."""
        out = []
        for pl in self._placements:
            p = pl.panel
            if p.isHidden() or p.is_popped_out():
                continue
            hint = self._auto_hints.get(p.panel_id, {})
            mw, mh = (int(v) for v in hint.get("min", (0, 0)))
            pw, ph = (int(v) for v in hint.get("pref", (0, 0)))
            if p.is_realized():
                ms, mn, sh = p.minimumSizeHint(), p.minimumSize(), p.sizeHint()
                mw, mh = max(mw, ms.width(), mn.width()), max(mh, ms.height(), mn.height())
                if not hint.get("pref"):
                    pw, ph = sh.width(), sh.height()
            if mw <= 0 or mh <= 0:
                mw, mh = max(mw, 320), max(mh, 200)
            if not pw or not ph:
                pw, ph = int(mw * 1.3), int(mh * 1.3)
            out.append(layout_solver.PanelInfo(
                id=p.panel_id, label=p.label, min_size=(mw, mh), pref_size=(pw, ph),
                tier=hint.get("tier", "status"), family=hint.get("family", ""),
                areas=tuple(hint.get("areas", layout_solver.AREAS)),
            ))
        return out

    def _declared_slots(self, ids: set[str]) -> list[tuple[str, list[str]]]:
        """The declared placement as solver slots (a starting point for the search)."""
        slots: dict[tuple, tuple[str, list[str]]] = {}
        for pl in self._placements:
            pid = pl.panel.panel_id
            if pid not in ids:
                continue
            area = pl.area if pl.area in _AREA_MAP else "right"
            key = (area, "tab", pl.tab_group) if pl.placement == "tab" else (area, "dock", pid)
            slots.setdefault(key, (area, []))[1].append(pid)
        return list(slots.values())

    def _current_slots(self, ids: set[str]) -> list[tuple[str, list[str]]]:
        """The arrangement on screen as solver slots, raised panel first."""
        names = {q: name for name, q in _AREA_MAP.items()}
        slots, seen = [], set()
        docks = sorted((self._by_id[pid] for pid in ids), key=lambda p: (p.y(), p.x()))
        for p in docks:
            if p.panel_id in seen:
                continue
            group = [p] + [q for q in self.tabifiedDockWidgets(p)
                           if isinstance(q, _PanelDockBase) and q.panel_id in ids]
            group.sort(key=lambda q: q.visibleRegion().isEmpty())
            seen.update(q.panel_id for q in group)
            slots.append((names.get(self.dockWidgetArea(p), "right"), [q.panel_id for q in group]))
        return slots

    def _solve_layout(self, width: int, height: int) -> Optional[layout_solver.LayoutSolution]:
        panels = self._auto_panels()
        if not panels:
            self.statusBar().showMessage("Auto-arrange: no docked panel is shown", 4000)
            return None
        ids = {p.id for p in panels}
        initial, stay = self._declared_slots(ids), None
        if self._auto_on_open:
            initial = self._current_slots(ids)
            stay = {pid: area for area, members in initial for pid in members}
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            return layout_solver.solve(
                panels, width, height, initial=initial, stay=stay,
                max_evals=self.AUTO_ARRANGE_EVALS, time_budget_s=self.AUTO_ARRANGE_MAX_S,
                min_pad=self.AUTO_ARRANGE_PAD, stacks=self._auto_stacks,
            )
        finally:
            QApplication.restoreOverrideCursor()

    def _auto_arrange(self, fill_screen: bool = False) -> None:
        """Layout -> Auto-arrange: re-dock the shown panels to suit the window
        (maximized first when *fill_screen*)."""
        self._auto_on_open = False
        self._remember_for_undo()
        self._settings.remove(self._layout_key("fit_on_open_skip"))
        if fill_screen and not self.isMaximized():
            self.showMaximized()
            QTimer.singleShot(300, self._auto_arrange_now)   # let the maximize land first
            return
        self._auto_arrange_now()

    def _auto_arrange_now(self, passes: Optional[int] = None,
                          target: Optional[tuple[int, int]] = None) -> None:
        """Solve for *target* (window client size; default: this window capped
        to its screen) and apply.  Once the docks are sized and their bodies
        built, :meth:`_auto_check_fit` compares what Qt needs with the target
        and, while *passes* are left, solves again with the measured sizes."""
        passes = self.AUTO_ARRANGE_PASSES if passes is None else passes
        tw, th = target if target is not None else self._auto_target_size()
        rw, rh = self._dock_region_size()
        # the dock region of a window of the target size (same chrome as now)
        w, h = max(1, tw - (self.width() - rw)), max(1, th - (self.height() - rh))
        sol = self._solve_layout(w, h)
        if sol is None:
            self._auto_target = None
            return
        self._auto_report = sol.render_ascii(100) + "\n\n" + sol.report()
        _LOG.info("auto-arrange for %dx%d (window %dx%d, now %dx%d):\n%s",
                  w, h, tw, th, self.width(), self.height(), self._auto_report)
        self._auto_target = (tw, th)
        self._auto_passes_left = max(0, passes - 1) if sol.fits else 0
        self._auto_summary = sol.summary()
        self._apply_solution(sol)
        if not sol.fits and not self._auto_on_open:
            QMessageBox.warning(
                self, "Auto-arrange",
                "The shown panels do not fit this window even with every stack used:\n\n"
                f"{sol.summary()}\n\nClose a panel or pop one out, or use a larger window, "
                "then auto-arrange again.  (Layout ▸ Auto-arrange ▸ Last report shows the details.)")

    def _auto_check_fit(self) -> None:
        """After an auto-arrange is on screen with its bodies built: does Qt's
        minimum size for the window fit the target?  If not (a body needs more
        than its hint said), solve once more with the measured sizes; then say
        how it ended, and bring a window that was grown back to the target."""
        if self._auto_target is None or not self._auto_sized or self._realize_queue:
            return
        tw, th = self._auto_target
        need = self.minimumSizeHint()
        over = need.width() > tw or need.height() > th
        if over and self._auto_passes_left > 0:
            _LOG.info("auto-arrange: Qt needs %dx%d for this layout, the target is %dx%d; "
                      "solving again with the measured panel sizes", need.width(), need.height(), tw, th)
            self._auto_arrange_now(passes=self._auto_passes_left, target=(tw, th))
            return
        self._auto_target = None
        on_open, self._auto_on_open = self._auto_on_open, False
        if over:
            _LOG.warning("auto-arrange: the layout needs %dx%d, more than the target %dx%d",
                         need.width(), need.height(), tw, th)
            self.statusBar().showMessage(
                f"Auto-arranged, but the panels need at least {need.width()}x{need.height()} px and the "
                f"window has {tw}x{th}: close a panel or pop one out, then auto-arrange again.", 20000)
            return
        self._applying_until = time.monotonic() + 1.0
        self._fit_window(tw, th)
        if on_open:
            self.statusBar().showMessage(
                "Panels were rearranged to fit this screen.  Some may be behind tabs.", 30000)
            return
        self.statusBar().showMessage(
            f"Auto-arranged — {self._auto_summary}.  Layout ▸ Save as new layout… keeps it.", 15000)

    # --- fit on open ------------------------------------------------------

    #: Part of the window off screen that is ignored (px): a maximized
    #: window's borders, and the invisible borders Windows gives a window.
    OFFSCREEN_SLACK = 16

    def _screen_key(self) -> str:
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return ""
        size = screen.availableGeometry().size()
        return f"{size.width()}x{size.height()}"

    def _partly_off_screen(self) -> bool:
        """Is some of the window on no screen?  (A window spread over two
        monitors is not.)"""
        slack = self.OFFSCREEN_SLACK
        window = self.frameGeometry().adjusted(slack, slack, -slack, -slack)
        on = [s for s in QApplication.screens() if s.geometry().intersects(window)]
        hidden = QRegion(window)
        for screen in on:
            # Across two monitors a taskbar may cover part of it; that is the user's choice.
            hidden = hidden.subtracted(QRegion(screen.geometry() if len(on) > 1 else screen.availableGeometry()))
        return not hidden.isEmpty()

    def _fit_on_open(self) -> None:
        """Once, when the startup panels are built: if the window hangs off the
        screen because its panels need more room than there is, rearrange them
        to fit.  A layout that fits is left alone, and so is one the user put
        back after a fit on a screen of this size."""
        if self._closing_now or self.isMinimized() or not self.isVisible() or not self._partly_off_screen():
            return
        need = self.minimumSizeHint()
        lw, lh = self._screen_client_limit()
        if need.width() <= lw and need.height() <= lh:
            self._pull_onto_screen(lw, lh)   # the panels fit; only the window is too big or misplaced
            return
        key = self._screen_key()
        if self._settings.value(self._layout_key("fit_on_open_skip")) == key:
            return
        _LOG.info("the layout needs %dx%d, this screen has %dx%d: rearranging the panels",
                  need.width(), need.height(), lw, lh)
        if not self._fitted_on_open:      # a second fit must not replace what "Put panels back" restores
            self._remember_for_undo(fitted_for=key)
        self._fitted_on_open = True
        self.statusBar().showMessage("Fitting the panels to this screen…")
        self._auto_on_open = True
        self._applying_until = time.monotonic() + 2.0
        if not self.isMaximized():
            self.showMaximized()
        QTimer.singleShot(300, self._auto_arrange_now)   # let the maximize land first

    # --- panels that load late --------------------------------------------

    #: How long the room of a panel that has not loaded yet is held (ms).
    LATE_PANEL_HOLD_MS = 60000

    def _reserve_for_late_panels(self) -> None:
        """Hold the room a panel that loads late needed last time, so the saved
        layout and the fit on open are right before its content is there."""
        for panel in self._panels:
            pid = panel.panel_id
            if self._content_loaded(panel) is not False:
                continue
            self._late_panels[pid] = (0, 0)
            try:
                w, h = (int(v) for v in json.loads(self._settings.value(self._layout_key(f"loaded_size/{pid}"))))
            except Exception:
                continue           # never seen loaded on this PC
            self._late_panels[pid] = (max(0, w), max(0, h))
            panel.setMinimumSize(*self._late_panels[pid])
        if self._late_panels:
            QTimer.singleShot(self.LATE_PANEL_HOLD_MS, self._release_late_panels)

    @staticmethod
    def _content_loaded(panel: _PanelDockBase) -> Optional[bool]:
        """None: the panel does not load late (or is not built)."""
        fn = getattr(panel.body_widget(), "content_loaded", None) if panel.is_realized() else None
        try:
            return bool(fn()) if callable(fn) else None
        except Exception:
            _LOG.exception("content_loaded() failed for panel %s", panel.panel_id)
            return None

    def _release_late_panels(self) -> None:
        for pid in self._late_panels:
            self._late_panels[pid] = (0, 0)
            self._by_id[pid].setMinimumSize(0, 0)

    def _on_late_panel_loaded(self) -> None:
        """A panel that loads late may have its content now: let it size itself,
        and undo what its growth did to the other panels."""
        if self._closing_now:
            return
        squeezed = False
        for pid in list(self._late_panels):
            panel = self._by_id[pid]
            if self._content_loaded(panel) is False:
                continue
            held_w, held_h = self._late_panels.pop(pid)
            need = panel.minimumSizeHint()
            squeezed |= need.width() > held_w or need.height() > held_h
            panel.setMinimumSize(0, 0)
            self._settings.setValue(self._layout_key(f"loaded_size/{pid}"),
                                    json.dumps([need.width(), need.height()]))
        if not squeezed or self._user_changed_layout:
            return
        if self._last_loaded_layout and not self._fitted_on_open:
            front = [p for p in self._panels if not p.visibleRegion().isEmpty()]
            self._applying_until = time.monotonic() + 1.0
            self._apply_layout_snapshot(self._last_loaded_layout)
            for panel in front:
                if not panel.isHidden():
                    panel.raise_()
        QTimer.singleShot(300, self._fit_on_open)

    def _pull_onto_screen(self, width: int, height: int) -> None:
        """Shrink the window to *width* x *height* if larger, and move it wholly onto its screen."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None or self.isMaximized():
            return
        self._applying_until = time.monotonic() + 1.0
        self._fit_window(width, height)
        avail, frame = screen.availableGeometry(), self.frameGeometry()
        self.move(max(avail.left(), min(frame.left(), avail.right() + 1 - frame.width())),
                  max(avail.top(), min(frame.top(), avail.bottom() + 1 - frame.height())))

    # --- undo -------------------------------------------------------------

    def _remember_for_undo(self, fitted_for: str = "") -> None:
        """Keep the arrangement about to be replaced.  *fitted_for*: the screen
        a fit on open is for; that one is also kept in the settings, so it can
        still be put back after a restart."""
        self._undo = {**self._capture_snapshot().to_json(), "active": self._layouts.active,
                      "modified": self._layouts.modified, "fitted_for": fitted_for}
        if fitted_for:
            self._settings.setValue(self._layout_key("before_fit"), json.dumps(self._undo))
            self._settings.sync()
        self._put_back_btn.setVisible(bool(fitted_for))
        self._put_back_act.setEnabled(True)

    def _load_kept_undo(self) -> None:
        """At startup: the arrangement an earlier fit on open replaced, if any."""
        try:
            kept = json.loads(self._settings.value(self._layout_key("before_fit")) or "null")
        except Exception:
            kept = None
        if isinstance(kept, dict):
            self._undo = kept
            self._put_back_act.setEnabled(True)

    def _put_layout_back(self) -> None:
        """Undo the last layout change (auto-arrange, fit on open, another layout chosen)."""
        undo, self._undo = self._undo, None
        self._put_back_btn.hide()
        self._put_back_act.setEnabled(False)
        if not undo:
            return
        self._auto_target, self._auto_on_open = None, False
        try:
            ok = self._apply_named_snapshot(LayoutSnapshot.from_json(undo))
        except Exception:
            _LOG.exception("could not put the layout back")
            ok = False
        if not ok:
            self.statusBar().showMessage("The previous layout could not be put back", 8000)
            return
        for panel in self._panels:
            if not panel.visibleRegion().isEmpty():
                self._ensure_realized(panel)
        self._layouts.active = undo.get("active", "")
        self._layouts.modified = bool(undo.get("modified"))
        self._refresh_layout_picker()
        message = "Panels put back as they were"
        if undo.get("fitted_for"):
            if undo["fitted_for"] == self._screen_key():
                # Put back on the screen it was fitted for: do not fit it there again.
                self._settings.setValue(self._layout_key("fit_on_open_skip"), undo["fitted_for"])
                message += ".  They will open this way on this screen from now on"
            self._settings.remove(self._layout_key("before_fit"))
            self._settings.sync()
        self.statusBar().showMessage(message, 10000)

    def _apply_solution(self, sol: layout_solver.LayoutSolution) -> None:
        """Put a solver layout on screen: re-dock the panels it names, then size the docks."""
        plan = sol.placements()
        placements = [
            replace(self._placement_of[pid], area=cfg["dock_area"], placement=cfg["placement"],
                    tab_group=cfg["tab_group"])
            for pid, cfg in plan.items() if pid in self._placement_of
        ]
        self._applying_until = time.monotonic() + 1.5
        self._auto_sized = False
        for pl in placements:
            try:
                pl.panel.setFloating(False)
                self.removeDockWidget(pl.panel)
            except Exception:
                pass
        self._place_default_layout(placements)
        for pl in placements:
            pl.panel.show()
        self._update_center_policy()
        for slot in sol.slots:
            self._by_id[slot.raised].raise_()
        for pl in placements:
            if not pl.panel.visibleRegion().isEmpty() or pl.panel.panel_id in {s.raised for s in sol.slots}:
                self._ensure_realized(pl.panel)
        # Qt lays the docks out on the next pass; size them after it.
        QTimer.singleShot(0, lambda s=sol: self._resize_to_solution(s))
        self._last_loaded_layout = None
        self._layouts.active = ""
        self._layouts.modified = False
        self._refresh_layout_picker()
        self._mark_layout_dirty()

    def _resize_to_solution(self, sol: layout_solver.LayoutSolution) -> None:
        """Every slot's size in one resizeDocks call per orientation (separate
        calls per area undo each other; checked offscreen, worst slot ~16 px off).

        The window is brought back to the target size first: the layout it
        had may have grown it, and the dock sizes are for the target.
        """
        self._applying_until = time.monotonic() + 1.0
        self._update_center_policy()
        if self._auto_target is not None and self._fit_window(*self._auto_target):
            # let the new window size land, then size the docks in it
            QTimer.singleShot(50, lambda s=sol: self._size_docks_to_solution(s))
            return
        self._size_docks_to_solution(sol)

    def _size_docks_to_solution(self, sol: layout_solver.LayoutSolution) -> None:
        self._applying_until = time.monotonic() + 1.0
        docks = [self._by_id[s.raised] for s in sol.slots]
        try:
            self.resizeDocks(docks, [max(1, s.content_h) for s in sol.slots], Qt.Orientation.Vertical)
            self.resizeDocks(docks, [max(1, s.w) for s in sol.slots], Qt.Orientation.Horizontal)
        except Exception:
            _LOG.exception("auto-arrange: resizing the docks failed")
        # Bodies still being built resize their docks; put this back once they exist.
        if self._realize_queue:
            self._reapply_state = self.saveState()
        self._mark_layout_dirty()
        # Checked now, or by _realize_next once the queued bodies exist.
        self._auto_sized = True
        QTimer.singleShot(0, self._auto_check_fit)

    def _preview_auto_layout(self) -> None:
        """Layout -> Auto-arrange -> Preview for a display size: solve, show, apply nothing."""
        screen = self.screen() or QApplication.primaryScreen()
        size = screen.size() if screen is not None else None
        default = f"{size.width()}x{size.height()}" if size is not None else "1920x1080"
        text, ok = QInputDialog.getText(
            self, "Auto-arrange preview",
            "Display resolution, W x H (window chrome is subtracted; the panels\n"
            "are the ones docked and shown here):", text=default)
        if not ok:
            return
        try:
            dw_, dh_ = (int(v) for v in text.lower().replace(" ", "").replace("×", "x").split("x"))
        except ValueError:
            QMessageBox.warning(self, "Auto-arrange preview", f"'{text}' is not W x H, e.g. 2560x1440.")
            return
        rw, rh = layout_solver.region_for_display(dw_, dh_)
        sol = self._solve_layout(rw, rh)
        if sol is not None:
            self._show_text_dialog(f"Auto-arrange preview — {dw_}x{dh_} display",
                                   sol.render_ascii(110) + "\n\n" + sol.report())

    def _show_auto_report(self) -> None:
        self._show_text_dialog("Auto-arrange — last report",
                               self._auto_report or "No auto-arrange has run in this window yet.")

    def _show_text_dialog(self, title: str, text: str) -> None:
        dlg = QDialog(self)
        dlg.setWindowTitle(title)
        lay = QVBoxLayout(dlg)
        view = QPlainTextEdit(dlg)
        view.setReadOnly(True)
        view.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        font = QFont("Consolas")
        font.setStyleHint(QFont.StyleHint.Monospace)
        view.setFont(font)
        view.setPlainText(text)
        lay.addWidget(view)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close, dlg)
        buttons.rejected.connect(dlg.reject)
        lay.addWidget(buttons)
        dlg.resize(1000, 700)
        dlg.exec()

    # ------------------------------------------------------------------
    # Per-panel wiring
    # ------------------------------------------------------------------

    def _wire_panel(self, panel: _PanelDockBase) -> None:
        hdr = panel.header()
        hdr.popout_clicked.connect(lambda _c=False, p=panel: self.toggle_popout(p))
        panel.visibilityChanged.connect(lambda vis, p=panel: self._on_panel_visibility(p, vis))
        panel.dockLocationChanged.connect(lambda _a: self._note_user_layout_change())
        panel.visibilityChanged.connect(lambda _v: self._center_policy_timer.start())
        panel.dockLocationChanged.connect(lambda _a: self._center_policy_timer.start())
        panel.topLevelChanged.connect(lambda f, p=panel: self._on_panel_top_level(p, f))
        # Dock sizes change without any signal (splitter drags, a neighbour
        # shown or hidden): watch the resize events so they are saved too.
        panel.installEventFilter(self)

    def _on_panel_visibility(self, panel: _PanelDockBase, visible: bool) -> None:
        if visible and not panel.is_popped_out():
            self._ensure_realized(panel)
        act = self._panel_actions.get(panel.panel_id)
        if act is not None:
            shown = not panel.isHidden() or panel.is_popped_out()
            # A tab switch fires visibilityChanged too; only a panel shown or
            # closed (its menu tick flips) changes the arrangement.
            if act.isChecked() != shown:
                act.setChecked(shown)
                if not shown and self._layout_ready and time.monotonic() >= self._applying_until:
                    self.statusBar().showMessage(
                        f"{panel.label} closed.  To open it again: Panels menu, or Find (Ctrl+F).", 8000)
                self._note_user_layout_change()
        self._mark_layout_dirty()

    def _on_focus_changed(self, _old: Optional[QWidget], new: Optional[QWidget]) -> None:
        active = self._panel_for_widget(new)
        for panel in self._panels:
            panel.set_active(panel is active)

    def _panel_for_widget(self, w: Optional[QWidget]) -> Optional[_PanelDockBase]:
        while w is not None:
            if isinstance(w, _PanelDockBase):
                return w
            if isinstance(w, PanelWindow):
                return w.panel
            w = w.parentWidget()
        return None

    # ------------------------------------------------------------------
    # Menu / toolbar
    # ------------------------------------------------------------------

    def _build_menu(self) -> None:
        mb = self.menuBar()
        set_help(mb,
            "One window that holds all the lab's panels. You can move, stack, hide or pop out "
            "each one. On a server dashboard, do not close the window casually: that stops the "
            "servers it started, for everyone.",
            title="Dashboard window")

        # --- Panels -----------------------------------------------------
        panels_menu = mb.addMenu("&Panels")
        set_help(panels_menu.menuAction(),
            "A list of all the panels, with a tick by the ones you can see. Use it to show or "
            "hide one, or to bring back panels in their own windows.",
            title="Panels")
        self._find_act = QAction("Find panel…", self)
        # Plain Ctrl+F is caught in keyPressEvent instead, so a panel with a
        # search of its own (device control) keeps Ctrl+F while it has focus.
        self._find_act.setShortcut(QKeySequence("Ctrl+Shift+F"))
        self._find_act.setToolTip("Find a panel by name and bring it to the front (Ctrl+F)")
        self._find_act.triggered.connect(self.open_panel_finder)
        panels_menu.addAction(self._find_act)
        self._bring_menu = panels_menu.addMenu("Bring to front")
        self._bring_menu.aboutToShow.connect(lambda: self._fill_bring_to_front_menu(self._bring_menu))
        panels_menu.addSeparator()
        for i, panel in enumerate(self._panels):
            act = _PanelAction(f"{panel.icon + '  ' if panel.icon else ''}{panel.label}", self,
                               lambda p=panel: self._panel_shortcut(p))
            act.setCheckable(True)
            act.setChecked(not panel.isHidden())
            if i < 9:
                act.setShortcut(QKeySequence(f"Ctrl+{i + 1}"))
            act.triggered.connect(lambda checked, p=panel: self._panel_action_triggered(p, checked))
            panels_menu.addAction(act)
            self._panel_actions[panel.panel_id] = act
        panels_menu.addSeparator()
        self._popped_menu = panels_menu.addMenu("Popped-out windows")
        self._popped_menu.aboutToShow.connect(self._rebuild_popped_menu)
        show_all = QAction("Show all panels", self)
        show_all.triggered.connect(self._show_all_panels)
        panels_menu.addAction(show_all)

        # --- Layout -----------------------------------------------------
        self._layout_menu = mb.addMenu("&Layout")
        set_help(self._layout_menu.menuAction(),
            "Choose, save or manage arrangements of the panels. \"Put panels back as before\" "
            "undoes the last rearranging. Nothing here touches the hardware.",
            title="Layout")
        self._layout_menu.aboutToShow.connect(self._rebuild_layout_menu)
        self._revert_act = QAction("Revert to saved layout", self)
        self._revert_act.setToolTip("Re-apply the selected layout, dropping changes made since")
        self._revert_act.triggered.connect(self._revert_layout)
        self._put_back_act = QAction("Put panels back as before", self)
        self._put_back_act.setToolTip("Undo the last auto-arrange, or the last change to another layout")
        self._put_back_act.setEnabled(False)
        self._put_back_act.triggered.connect(self._put_layout_back)
        self._rebuild_layout_menu()

        # --- Servers (rebuilt on open so it reflects live state) ---------
        self._servers_menu = mb.addMenu("&Servers")
        set_help(self._servers_menu.menuAction(),
            "Start, stop or restart any server, including ones without a panel. Stopping one "
            "cuts everyone off from its hardware. Only the Monitor server and \"Stop all "
            "running servers\" ask first.",
            title="Servers",
            colors="Green: running. Yellow: starting or stopping. White: stopped. Red: "
                   "crashed. Orange: started somewhere else.")
        self._servers_menu.aboutToShow.connect(self._rebuild_servers_menu)

        # --- Tools ------------------------------------------------------
        tools_menu = mb.addMenu("&Tools")
        self._logs_act = QAction("Open log folder", self)
        set_help(self._logs_act,
            "Opens the folder on this computer where the dashboard keeps its record of "
            "messages. Useful when someone asks you for a log.",
            title="Open log folder")
        self._logs_act.setShortcut(QKeySequence("Ctrl+L"))
        self._logs_act.triggered.connect(self._open_log_folder)
        tools_menu.addAction(self._logs_act)
        self._errors_act = QAction("Show recent errors", self)
        set_help(self._errors_act,
            "Opens the \"Log\" panel with only warnings and errors showing. It also clears any "
            "word typed in its search box.",
            title="Show recent errors")
        self._errors_act.setShortcut(QKeySequence("Ctrl+E"))
        self._errors_act.triggered.connect(self._show_recent_errors)
        tools_menu.addAction(self._errors_act)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main", self)
        tb.setObjectName("DashboardToolbar")
        tb.setMovable(False)
        tb.setFloatable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        find_btn = QToolButton(tb)
        set_help(find_btn,
            "Type a panel's name, or a word for what it does, such as \"queue\". The panel "
            "comes to the front, even if it was hidden or behind a tab. Ctrl+F also opens this.",
            title="🔍 Find panel")
        find_btn.setDefaultAction(self._find_act)
        find_btn.setText("\U0001F50D Find panel")
        find_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        tb.addWidget(find_btn)
        self._find_btn = find_btn
        tb.addSeparator()
        tb.addAction(self._logs_act)
        tb.addAction(self._errors_act)
        tb.addSeparator()
        picker = LayoutPicker(tb)
        picker.apply_requested.connect(self._select_layout)
        picker.add_requested.connect(self._add_layout)
        picker.rename_requested.connect(self._rename_layout)
        picker.overwrite_requested.connect(self._overwrite_layout)
        picker.delete_requested.connect(self._delete_layout)
        picker.import_requested.connect(self._load_layout_from_file)
        picker.export_requested.connect(self._save_layout_to_file)
        picker.auto_arrange_requested.connect(lambda fill: self._auto_arrange(fill_screen=fill))
        tb.addWidget(picker)
        self._layout_picker = picker
        self.addToolBar(Qt.ToolBarArea.TopToolBarArea, tb)
        self._toolbar = tb

    def _panel_shortcut(self, panel: _PanelDockBase) -> bool:
        """Ctrl+1 .. Ctrl+9.  A panel behind another tab comes to the front;
        otherwise (False) the key shows or closes it like its menu entry."""
        if panel.is_popped_out() or panel.isHidden() or not panel.visibleRegion().isEmpty():
            return False
        self.bring_to_front(panel)
        return True

    def _panel_action_triggered(self, panel: _PanelDockBase, checked: bool) -> None:
        if panel.is_popped_out():
            win = self._popped.get(panel.panel_id)
            if win is not None:
                win.showNormal()
                win.raise_()
                win.activateWindow()
            act = self._panel_actions.get(panel.panel_id)
            if act is not None:
                act.setChecked(True)
            return
        if checked:
            panel.show()
            panel.raise_()
            self._ensure_realized(panel)
            body = panel.body_widget()
            if body is not None:
                body.setFocus()
        else:
            panel.hide()
        self._note_user_layout_change()

    # ------------------------------------------------------------------
    # Find panel / bring to front
    # ------------------------------------------------------------------

    def _panel_state_note(self, panel: _PanelDockBase) -> str:
        if panel.is_popped_out():
            return "popped out"
        if panel.isHidden():
            return "closed"
        return ""

    def _panel_entries(self) -> list[PanelEntry]:
        return [PanelEntry(p.panel_id, p.label, p.icon, self._panel_state_note(p),
                           self._search_words.get(p.panel_id, ""))
                for p in self._panels]

    def bring_to_front(self, panel: _PanelDockBase) -> None:
        """Put *panel* where the user can see it: re-open it if it was
        closed, select its tab if it is stacked behind others, raise its
        window if popped out; then focus it and flash its frame."""
        if panel.is_popped_out():
            win = self._popped.get(panel.panel_id)
            if win is not None:
                if win.isMinimized():
                    win.showNormal()
                win.show()
                win.raise_()
                win.activateWindow()
            panel.flash()
            return
        was_hidden = panel.isHidden()
        panel.show()
        panel.raise_()             # selects its tab when tabified
        self._ensure_realized(panel)
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()
        act = self._panel_actions.get(panel.panel_id)
        if act is not None and not act.isChecked():
            act.setChecked(True)
        if was_hidden:
            self._note_user_layout_change()
        body = panel.body_widget()
        if body is not None:
            body.setFocus(Qt.FocusReason.OtherFocusReason)
        else:
            # Body still a placeholder (lazy): focus it once it is built.
            def _focus_when_built(p, panel=panel):
                try:
                    panel.body_realized.disconnect(_focus_when_built)
                except TypeError:
                    pass
                b = panel.body_widget()
                if b is not None and not panel.isHidden():
                    b.setFocus(Qt.FocusReason.OtherFocusReason)
            panel.body_realized.connect(_focus_when_built)
        panel.flash()

    def bring_to_front_id(self, panel_id: str) -> None:
        panel = self._by_id.get(panel_id)
        if panel is not None:
            self.bring_to_front(panel)

    def _fill_bring_to_front_menu(self, menu: QMenu) -> None:
        """One entry per panel: click to bring it to the front."""
        menu.clear()
        for panel in self._panels:
            note = self._panel_state_note(panel)
            text = f"{panel.icon + '  ' if panel.icon else ''}{panel.label}"
            act = QAction(f"{text}    ({note})" if note else text, menu)
            act.triggered.connect(lambda _c=False, p=panel: self.bring_to_front(p))
            menu.addAction(act)

    def open_panel_finder(self) -> PanelFinder:
        """Pop up the Find-panel search box under the toolbar."""
        if self._finder is not None:
            try:
                self._finder.close()
            except RuntimeError:
                pass
        finder = PanelFinder(self._panel_entries(), self)
        finder.chosen.connect(self.bring_to_front_id)
        finder.destroyed.connect(lambda *_a: setattr(self, "_finder", None))
        self._finder = finder
        top = self.menuBar().height() + (self._toolbar.height() if self._toolbar.isVisible() else 0)
        finder.popup_at(self.mapToGlobal(self.rect().topLeft()) + QPoint(self.width() // 2, top + 4))
        return finder

    def createPopupMenu(self) -> QMenu:  # noqa: N802 - Qt API
        """The right-click menu over the docks, tab bars and toolbar:
        Find / Bring to front, then the panels' show / hide ticks (the same
        actions as the Panels menu, so a popped-out panel is handled too)."""
        menu = QMenu(self)
        menu.addAction(self._find_act)
        bring = menu.addMenu("Bring to front")
        self._fill_bring_to_front_menu(bring)
        menu.addSeparator()
        for panel in self._panels:
            act = self._panel_actions.get(panel.panel_id)
            if act is not None:
                menu.addAction(act)
        menu.addSeparator()
        show_all = QAction("Show all panels", menu)
        show_all.triggered.connect(self._show_all_panels)
        menu.addAction(show_all)
        whats_this.add_panel_entry(menu, self._panels)
        return menu

    def keyPressEvent(self, ev):  # noqa: N802 - Qt API
        # Ctrl+F reaches here only when nothing focused claimed it (a panel's
        # own search, e.g. device control's channel search, keeps it).
        if (ev.key() == Qt.Key.Key_F
                and ev.modifiers() == Qt.KeyboardModifier.ControlModifier):
            self.open_panel_finder()
            ev.accept()
            return
        super().keyPressEvent(ev)

    def _show_all_panels(self) -> None:
        for panel in self._panels:
            if not panel.is_popped_out():
                panel.show()
        self._note_user_layout_change()

    def _rebuild_popped_menu(self) -> None:
        menu = self._popped_menu
        menu.clear()
        if not self._popped:
            empty = QAction("(none)", self)
            empty.setEnabled(False)
            menu.addAction(empty)
            return
        for pid, win in sorted(self._popped.items()):
            act = QAction(f"Return '{win.panel.label}' to dashboard", self)
            act.triggered.connect(lambda _c=False, p=win.panel: self.return_panel(p))
            menu.addAction(act)
        menu.addSeparator()
        all_act = QAction("Return all", self)
        all_act.triggered.connect(lambda: [self.return_panel(self._by_id[pid]) for pid in list(self._popped)])
        menu.addAction(all_act)

    def _rebuild_servers_menu(self) -> None:
        menu = self._servers_menu
        menu.clear()
        if not self._supervisors:
            empty = QAction("(no servers registered)", self)
            empty.setEnabled(False)
            menu.addAction(empty)
            return
        _DOT = {
            "RUNNING": "\U0001f7e2", "STARTING": "\U0001f7e1", "STOPPING": "\U0001f7e1",
            "IDLE": "⚪", "CRASHED": "\U0001f534", "FAILED": "\U0001f534",
            "EXTERNAL": "\U0001f7e0",
        }
        for sid in sorted(self._supervisors):
            sup = self._supervisors[sid]
            state_name = getattr(getattr(sup, "state", None), "name", "?")
            label = self._supervisor_labels.get(sid, sid)
            sub = menu.addMenu(f"{_DOT.get(state_name, chr(0x26AA))}  {label}  —  {state_name.lower()}")
            start = QAction("Start", self)
            start.setEnabled(state_name in ("IDLE", "CRASHED", "EXTERNAL"))
            start.triggered.connect(lambda _c=False, s=sup: s.reset_and_start() if getattr(s, "state", None) == SupervisorState.CRASHED else s.start())
            sub.addAction(start)
            stop = QAction("Stop", self)
            stop.setEnabled(state_name in ("RUNNING", "STARTING"))
            stop.triggered.connect(lambda _c=False, s=sup, i=sid: self._server_menu_action(i, s, "stop"))
            sub.addAction(stop)
            restart = QAction("Restart", self)
            restart.setEnabled(state_name in ("RUNNING", "CRASHED", "IDLE"))
            restart.triggered.connect(lambda _c=False, s=sup, i=sid: self._server_menu_action(i, s, "restart"))
            sub.addAction(restart)
            if state_name == "FAILED":
                reset = QAction("Reset failure and start", self)
                reset.triggered.connect(lambda _c=False, s=sup: s.reset_and_start())
                sub.addAction(reset)
            pnl = self._by_id.get(sid)
            if pnl is not None:
                sub.addSeparator()
                show = QAction("Show panel", self)
                show.triggered.connect(lambda _c=False, p=pnl: self._panel_action_triggered(p, True))
                sub.addAction(show)
        menu.addSeparator()
        if self._autostart_ids:
            start_auto = QAction(f"Start autostart set ({len(self._autostart_ids)})", self)
            start_auto.triggered.connect(self._do_autostart)
            menu.addAction(start_auto)
        stop_all = QAction("Stop all running servers", self)
        stop_all.triggered.connect(self._stop_all_servers)
        menu.addAction(stop_all)

    def _server_menu_action(self, sid: str, sup, action: str) -> None:
        """Stop or restart *sup* from the Servers menu; asks first if it would end a live process."""
        live = getattr(getattr(sup, "state", None), "name", "?") in ("RUNNING", "STARTING")
        if live and self._server_confirm is not None and not self._server_confirm(self, sid, action):
            return
        getattr(sup, action)()

    def _stop_all_servers(self) -> None:
        running = [s for s in self._supervisors.values() if getattr(s, "is_alive", lambda: False)()]
        if not running:
            return
        reply = QMessageBox.question(
            self, "Stop all servers?",
            f"Stop {len(running)} running server(s)?  Hardware behind them stops responding until restarted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        for s in running:
            try:
                s.stop()
            except Exception:
                _LOG.exception("stop() failed for %s", getattr(s, "server_id", "?"))

    # ------------------------------------------------------------------
    # Status bar
    # ------------------------------------------------------------------

    def _build_status_bar(self) -> None:
        sb = QStatusBar(self)
        sb.setSizeGripEnabled(True)
        self.setStatusBar(sb)
        sb.showMessage("Loading…")

        def _perm(text: str = "", tip: str = "") -> QLabel:
            lbl = QLabel(text, sb)
            lbl.setStyleSheet(f"QLabel {{ color: {theme.FG_MUTED}; padding: 0 8px; }}")
            lbl.setToolTip(tip)
            sb.addPermanentWidget(lbl)
            return lbl

        # Shown only after a fit on open rearranged the panels.
        self._put_back_btn = QPushButton("Put panels back", sb)
        set_help(self._put_back_btn,
            "The dashboard did not fit this screen when it opened, so it rearranged the "
            "panels. Click to have them as they were. It then leaves them alone on this screen "
            "size, even if they do not fit.",
            title="Put panels back")
        self._put_back_btn.setToolTip("Undo the rearranging that was done to fit this screen")
        self._put_back_btn.clicked.connect(self._put_layout_back)
        self._put_back_btn.hide()
        sb.addPermanentWidget(self._put_back_btn)

        self._counts_btn = QToolButton(sb)
        set_help(self._counts_btn,
            "How many of this dashboard's servers are running and stopped. If any have "
            "crashed, it names them. Click it to open the \"Servers\" menu.",
            title="running / idle",
            colors="Text is red if any server crashed or failed, yellow if any is starting or "
                   "stopping, otherwise plain.")
        self._counts_btn.setAutoRaise(True)
        self._counts_btn.setToolTip("Server states — click for the Servers menu")
        self._counts_btn.setStyleSheet(f"QToolButton {{ color: {theme.FG}; padding: 0 8px; border: 0; }}")
        self._counts_btn.clicked.connect(self._popup_servers_menu)
        sb.addPermanentWidget(self._counts_btn)

        self._network_btn = NetworkLoadButton(self._host_ip, sb)
        sb.addPermanentWidget(self._network_btn)

        self._datadir_lbl = _perm("", "Shared data directory reachability")
        set_help(self._datadir_lbl,
            "Says whether this computer can reach the shared drive where the lab's data is "
            "kept. If it says \"data dir UNREACHABLE\", fix that before you take data.",
            title="data dir OK",
            colors="Gray \"data dir OK\": reachable. Red \"data dir UNREACHABLE\": not "
                   "reachable.")
        self._host_lbl = _perm(f"{platform.node()}  {self._host_ip}", "This PC and its lab-subnet IP")
        set_help(self._host_lbl,
            "The name and network address of the computer you are sitting at. Servers started "
            "from this dashboard run on it.",
            title="Computer name and address")

        self._log_btn = QToolButton(sb)
        set_help(self._log_btn,
            "Opens the folder of saved log files.",
            title="log")
        self._log_btn.setAutoRaise(True)
        self._log_btn.setText("log")
        self._log_btn.setStyleSheet(f"QToolButton {{ color: {theme.FG_MUTED}; padding: 0 8px; border: 0; }}")
        log_dir = active_log_dir()
        self._log_btn.setToolTip(f"Open log folder\n{log_dir}" if log_dir else "Log folder not configured")
        self._log_btn.clicked.connect(self._open_log_folder)
        sb.addPermanentWidget(self._log_btn)

        self._datadir_timer = QTimer(self)
        self._datadir_timer.setInterval(30000)
        self._datadir_timer.timeout.connect(self._probe_data_dir)
        self._datadir_timer.start()
        self._datadir_probe: Optional[_DataDirProbe] = None
        QTimer.singleShot(500, self._probe_data_dir)

    def _popup_servers_menu(self) -> None:
        self._rebuild_servers_menu()
        self._servers_menu.exec(self._counts_btn.mapToGlobal(self._counts_btn.rect().topLeft()))

    def _refresh_counts(self) -> None:
        self._update_remote_snapshot()
        if not self._supervisors:
            self._counts_btn.setVisible(False)
            return
        tally: dict[str, int] = {}
        bad_names: list[str] = []
        for sid, sup in self._supervisors.items():
            name = getattr(getattr(sup, "state", None), "name", "?")
            tally[name] = tally.get(name, 0) + 1
            if name in ("CRASHED", "FAILED"):
                bad_names.append(self._supervisor_labels.get(sid, sid))
        running = tally.get("RUNNING", 0) + tally.get("EXTERNAL", 0)
        bad = tally.get("CRASHED", 0) + tally.get("FAILED", 0)
        busy = tally.get("STARTING", 0) + tally.get("STOPPING", 0)
        idle = tally.get("IDLE", 0)
        parts = [f"<span style='color:{theme.OK}'>●</span> {running} running"]
        if busy:
            parts.append(f"<span style='color:{theme.WARN}'>●</span> {busy} busy")
        if bad:
            which = ", ".join(bad_names[:2]) + (f" and {bad - 2} more" if bad > 2 else "")
            parts.append(f"<span style='color:{theme.ERR}'>●</span> {bad} crashed: {which}")
        parts.append(f"<span style='color:{theme.OFF}'>○</span> {idle} idle")
        # QToolButton has no rich text; use a QLabel-like plain rendering.
        plain = f"● {running} running" + (f"   ● {busy} busy" if busy else "") \
            + (f"   ● {bad} crashed: {which}" if bad else "") + f"   ○ {idle} idle"
        color = theme.ERR if bad else (theme.WARN if busy else theme.FG)
        self._counts_btn.setText(plain)
        self._counts_btn.setStyleSheet(f"QToolButton {{ color: {color}; padding: 0 8px; border: 0; }}")
        self._counts_btn.setVisible(True)

    def _probe_data_dir(self) -> None:
        if self._datadir_probe is not None and self._datadir_probe.isRunning():
            return
        probe = _DataDirProbe(self)
        probe.result.connect(self._on_data_dir_probe)
        # Drop our reference before Qt deletes the C++ object, or the next
        # tick's isRunning() hits a deleted wrapper.
        probe.finished.connect(lambda p=probe: self._on_data_dir_probe_finished(p))
        probe.finished.connect(probe.deleteLater)
        self._datadir_probe = probe
        probe.start()

    def _on_data_dir_probe_finished(self, probe: "_DataDirProbe") -> None:
        if self._datadir_probe is probe:
            self._datadir_probe = None

    def _on_data_dir_probe(self, present) -> None:
        if present is None:
            self._datadir_lbl.setText("")
            return
        if present:
            self._datadir_lbl.setText("data dir OK")
            self._datadir_lbl.setStyleSheet(f"QLabel {{ color: {theme.FG_MUTED}; padding: 0 8px; }}")
        else:
            self._datadir_lbl.setText("data dir UNREACHABLE")
            self._datadir_lbl.setStyleSheet(f"QLabel {{ color: {theme.ERR}; padding: 0 8px; font-weight: 600; }}")

    # ------------------------------------------------------------------
    # Layout persistence
    # ------------------------------------------------------------------

    #: The working layout's keys.  Named layouts live beside them in the
    #: same group and survive a discard.
    _WORKING_KEYS = ("geometry", "state", "popped", "popped_geometry")

    def _layout_key(self, which: str) -> str:
        # Per-host so different lab PCs can keep their own arrangement.
        return f"dashboard/{self._kind}/{self._host_ip}/{which}"

    def _mark_layout_dirty(self) -> None:
        if self._layout_ready:
            self._layout_save_timer.start()

    def _note_user_layout_change(self) -> None:
        """The arrangement changed: save it, and flag the selected layout as changed."""
        if not self._layout_ready:
            return
        self._mark_layout_dirty()
        if time.monotonic() < self._applying_until:
            return
        self._user_changed_layout = True
        if self._layouts.active and not self._layouts.modified:
            self._layouts.modified = True
            self._refresh_layout_picker()

    def _layout_group(self) -> str:
        return f"dashboard/{self._kind}/{self._host_ip}"

    def _discard_saved_layout(self, reason: str) -> None:
        """Drop this host's working layout so startup uses the default placement."""
        _LOG.warning("Discarding saved layout (%s); starting with the default layout", reason)
        for which in self._WORKING_KEYS:
            self._settings.remove(self._layout_key(which))
        # The crash marker belongs to the layout dropped here: left set, it
        # would have the next launch drop the next layout too.
        self._settings.remove(self._layout_key("restore_pending"))
        self._settings.sync()
        self._last_loaded_layout = None
        self._layouts.active = DEFAULT_NAME
        self._layouts.modified = False
        self.statusBar().showMessage(f"Saved layout was bad ({reason}) - using the default layout", 10000)

    #: Name the working layout is kept under when restoring it crashed.
    RECOVERED_LAYOUT = "Layout before crash"

    def _keep_layout_that_crashed(self) -> str:
        """Keep the working layout, about to be discarded, as a named layout.
        Returns its name, "" if there was nothing to keep."""
        def read(which):
            value = self._settings.value(self._layout_key(which))
            return bytes(value) if value is not None else b""
        try:
            state = read("state")
            if not state:
                return ""
            popped = json.loads(self._settings.value(self._layout_key("popped")) or "[]")
            geometry = {pid: read(f"popped_geometry/{pid}") for pid in popped}
            self._layouts.put(self.RECOVERED_LAYOUT, LayoutSnapshot(
                geometry=read("geometry"), state=state, popped=popped,
                popped_geometry={pid: g for pid, g in geometry.items() if g}))
            return self.RECOVERED_LAYOUT
        except Exception:
            _LOG.exception("could not keep the layout that crashed")
            return ""

    def _guarded_restore(self, geo, state) -> bool:
        """restoreGeometry/restoreState behind a crash sentinel.

        A corrupt or incompatible saved state can make Qt abort the whole
        process inside restoreState(), which no try/except can catch.  The
        sentinel is written (and flushed) before the call and cleared after,
        so if it is still set on the next launch the saved layout is dropped.
        """
        pending = self._layout_key("restore_pending")
        self._settings.setValue(pending, True)
        self._settings.sync()
        try:
            if geo is not None and not self.restoreGeometry(geo):
                _LOG.warning("restoreGeometry rejected the saved geometry")
            if state is not None and not self.restoreState(state):
                _LOG.warning("restoreState rejected the saved dock state")
                return False
            # Panels are not floatable; a layout saved with a floating panel
            # would otherwise leave it with no way back into the dock.
            for panel in self._panels:
                if panel.isFloating():
                    panel.setFloating(False)
            self._update_center_policy()
            return True
        finally:
            self._settings.remove(pending)
            self._settings.sync()

    def _restore_layout(self) -> None:
        if self._settings.value(self._layout_key("restore_pending")) is not None:
            kept = self._keep_layout_that_crashed()
            self._discard_saved_layout("previous launch crashed while restoring it")
            if kept:
                self._startup_note = (
                    "The dashboard crashed while restoring your layout, so it opened with the default one.  "
                    f"The old one is in the Layout menu as '{kept}'.")
            return
        geo = self._settings.value(self._layout_key("geometry"))
        state = self._settings.value(self._layout_key("state"))
        if geo is None and state is None and not self._layouts.active:
            self._layouts.active = DEFAULT_NAME   # first launch: the default placement is on screen
        ok = False
        try:
            ok = self._guarded_restore(geo, state)
        except Exception as exc:
            _LOG.warning("Failed to restore layout, falling back to defaults: %r", exc)
        self._clamp_to_screen()
        if not ok and state is not None:
            self._discard_saved_layout("Qt rejected the saved dock state")
            return
        if geo is not None or state is not None:
            self._last_loaded_layout = {"geometry": geo, "state": state}

    def _clamp_to_screen(self) -> None:
        """Keep the window on a connected screen (an unplugged monitor must not strand it)."""
        app = QApplication.instance()
        if app is None:
            return
        try:
            frame = self.frameGeometry()
            if app.screenAt(frame.center()) is not None:
                return
            screen = app.primaryScreen()
            if screen is None:
                return
            avail = screen.availableGeometry()
            w = min(frame.width(), avail.width())
            h = min(frame.height(), avail.height())
            self.resize(w, h)
            self.move(avail.left() + (avail.width() - w) // 2, avail.top() + (avail.height() - h) // 2)
            _LOG.info("window geometry was off-screen; moved onto the primary screen")
        except Exception:
            pass

    def _save_layout(self) -> None:
        """Write the working layout (what the next launch opens to)."""
        try:
            self._settings.setValue(self._layout_key("geometry"), self.saveGeometry())
            self._settings.setValue(self._layout_key("state"), self.saveState())
            self._settings.setValue(self._layout_key("popped"), json.dumps(sorted(self._popped)))
            for pid, win in self._popped.items():
                self._settings.setValue(self._layout_key(f"popped_geometry/{pid}"), win.saved_geometry())
            self._settings.sync()
        except Exception as exc:
            _LOG.warning("Failed to save layout: %r", exc)

    def _apply_layout_snapshot(self, snap: Optional[dict]) -> bool:
        if not snap:
            return False
        try:
            ok = self._guarded_restore(snap.get("geometry"), snap.get("state"))
            self._clamp_to_screen()
            return ok
        except Exception as exc:
            _LOG.warning("Failed to apply layout snapshot: %r", exc)
            return False

    # --- named layouts ---------------------------------------------------

    def _capture_snapshot(self) -> LayoutSnapshot:
        return LayoutSnapshot(
            geometry=bytes(self.saveGeometry()),
            state=bytes(self.saveState()),
            popped=sorted(self._popped),
            popped_geometry={pid: bytes(win.saved_geometry()) for pid, win in self._popped.items()},
        )

    def _apply_named_snapshot(self, snap: LayoutSnapshot) -> bool:
        """Put a saved arrangement on screen, pop-outs included."""
        self._applying_until = time.monotonic() + 1.0
        geo = QByteArray(snap.geometry) if snap.geometry else None
        state = QByteArray(snap.state) if snap.state else None
        if state is None:
            return False
        for pid in list(self._popped):
            self.return_panel(self._by_id[pid])
        if not self._apply_layout_snapshot({"geometry": geo, "state": state}):
            return False
        for pid in snap.popped:
            panel = self._by_id.get(pid)
            if panel is not None:
                g = snap.popped_geometry.get(pid)
                self.pop_out(panel, geometry=QByteArray(g) if g else None)
        self._last_loaded_layout = {"geometry": geo, "state": state}
        # Bodies built from here on resize their docks; once they exist,
        # put the saved sizes back (as startup does).
        if self._realize_queue:
            self._reapply_state = state
        self._applying_until = time.monotonic() + 1.0
        self._mark_layout_dirty()
        return True

    def _select_layout(self, name: str) -> None:
        if name == DEFAULT_NAME:
            self._remember_for_undo()
            self._reset_to_default_layout()
            return
        snap = self._layouts.get(name)
        if snap is None:
            QMessageBox.warning(self, "Layout missing", f"There is no saved layout called '{name}'.")
            self._refresh_layout_picker()
            return
        self._remember_for_undo()
        if not self._apply_named_snapshot(snap):
            QMessageBox.warning(
                self, "Layout not applied",
                f"Qt rejected the saved dock state of '{name}' (it may have been saved with a "
                "different set of panels).",
            )
            return
        self._layouts.active = name
        self._layouts.modified = False
        self._refresh_layout_picker()
        self.statusBar().showMessage(f"Layout '{name}' applied", 3000)

    def _ask_layout_name(self, title: str, initial: str, *, renaming: Optional[str] = None) -> Optional[str]:
        text = initial
        while True:
            text, ok = QInputDialog.getText(self, title, "Layout name:", text=text)
            if not ok:
                return None
            problem = self._layouts.validate_name(text, renaming=renaming)
            if problem is None:
                return text.strip()
            QMessageBox.warning(self, title, problem)

    def _add_layout(self) -> None:
        suggestion = self._layouts.unique_name(f"Layout {len(self._layouts.names()) + 1}")
        name = self._ask_layout_name("Save layout", suggestion)
        if name is None:
            return
        self._layouts.put(name, self._capture_snapshot())
        self._layouts.active = name
        self._layouts.modified = False
        self._refresh_layout_picker()
        self.statusBar().showMessage(f"Saved the current arrangement as '{name}'", 4000)

    def _rename_layout(self, name: str) -> None:
        new = self._ask_layout_name("Rename layout", name, renaming=name)
        if new is None or new == name:
            return
        try:
            self._layouts.rename(name, new)
        except KeyError:
            QMessageBox.warning(self, "Layout missing", f"There is no saved layout called '{name}'.")
        self._refresh_layout_picker()

    def _overwrite_layout(self, name: str) -> None:
        reply = QMessageBox.question(
            self, "Save over layout?",
            f"Save the current arrangement over '{name}'?  What '{name}' held before is lost.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._layouts.put(name, self._capture_snapshot())
        self._layouts.active = name
        self._layouts.modified = False
        self._refresh_layout_picker()
        self.statusBar().showMessage(f"Saved the current arrangement over '{name}'", 4000)

    def _delete_layout(self, name: str) -> None:
        if not name or name == DEFAULT_NAME:
            return
        reply = QMessageBox.question(
            self, "Delete layout?",
            f"Delete the saved layout '{name}'?  The arrangement on screen stays as it is.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        self._layouts.delete(name)
        self._refresh_layout_picker()
        self.statusBar().showMessage(f"Deleted layout '{name}'", 4000)

    def _refresh_layout_picker(self) -> None:
        names = self._layouts.names()
        active = self._layouts.active
        if active and active != DEFAULT_NAME and active not in names:
            active = ""   # deleted by another dashboard on this host
        picker = getattr(self, "_layout_picker", None)
        if picker is not None:
            picker.set_entries(names, active, self._layouts.modified,
                               {n: self._layouts.saved_at(n) for n in names})
        revert = getattr(self, "_revert_act", None)
        if revert is not None:
            revert.setText(f"Revert to '{active}'" if active else "Revert to the layout loaded at startup")

    def _rebuild_layout_menu(self) -> None:
        """The Layout menu: the layouts (click: load), then Save / Save as
        new / Revert for the arrangement on screen, and one "Manage layouts"
        submenu holding each saved layout's own actions (save over, rename,
        delete) and import / export -- the top level never lists per-layout
        edits."""
        menu = self._layout_menu
        menu.clear()
        active = self._layouts.active
        names = self._layouts.names()
        modified = bool(self._layouts.modified)
        for name in [DEFAULT_NAME] + names:
            mark = " •" if (name == active and modified) else ""
            act = QAction(name + mark, menu)
            act.setCheckable(True)
            act.setChecked(name == active)
            if mark:
                act.setToolTip("changed since it was loaded or saved")
            act.triggered.connect(lambda _c=False, n=name: self._select_layout(n))
            menu.addAction(act)
        menu.addSeparator()
        self._refresh_layout_picker()
        save = QAction(f"Save '{active}'" if active in names else "Save", menu)
        save.setEnabled(active in names)
        save.setToolTip("Save the arrangement on screen over the selected layout"
                        if active in names else "Default is built in: use Save as new layout")
        save.triggered.connect(lambda _c=False, n=active: self._overwrite_layout(n))
        menu.addAction(save)
        add = QAction("Save as new layout…", menu)
        add.triggered.connect(self._add_layout)
        menu.addAction(add)
        self._revert_act.setEnabled(bool(active) or self._last_loaded_layout is not None)
        menu.addAction(self._revert_act)
        menu.addAction(self._put_back_act)
        auto = menu.addMenu("Auto-arrange")
        set_help(auto.menuAction(),
            "Arranges the panels for you so that they all fit. If there is not enough room, "
            "some go behind tabs. To undo it, choose \"Put panels back as before\" in the "
            "\"Layout\" menu.",
            title="Auto-arrange")
        auto.setToolTipsVisible(True)
        fit = QAction("Fit this window", auto)
        fit.setToolTip("Re-dock the shown panels for the window's present size: main panels "
                       "first, status panels stacked behind tabs when space runs out")
        fit.triggered.connect(lambda _c=False: self._auto_arrange(fill_screen=False))
        auto.addAction(fit)
        fill = QAction("Fit this screen (maximize)", auto)
        fill.triggered.connect(lambda _c=False: self._auto_arrange(fill_screen=True))
        auto.addAction(fill)
        auto.addSeparator()
        prev = QAction("Preview for a display size…", auto)
        prev.triggered.connect(self._preview_auto_layout)
        auto.addAction(prev)
        rep = QAction("Last report", auto)
        rep.setEnabled(bool(self._auto_report))
        rep.triggered.connect(self._show_auto_report)
        auto.addAction(rep)
        menu.addSeparator()
        manage = menu.addMenu("Manage layouts")
        for name in names:
            sub = manage.addMenu(name)
            over = QAction("Save current over it", sub)
            over.triggered.connect(lambda _c=False, n=name: self._overwrite_layout(n))
            sub.addAction(over)
            ren = QAction("Rename…", sub)
            ren.triggered.connect(lambda _c=False, n=name: self._rename_layout(n))
            sub.addAction(ren)
            dele = QAction("Delete…", sub)
            dele.triggered.connect(lambda _c=False, n=name: self._delete_layout(n))
            sub.addAction(dele)
        if names:
            manage.addSeparator()
        imp = QAction("Import from file…", manage)
        imp.triggered.connect(self._load_layout_from_file)
        manage.addAction(imp)
        exp = QAction("Export current to file…", manage)
        exp.triggered.connect(self._save_layout_to_file)
        manage.addAction(exp)

    def _revert_layout(self) -> None:
        active = self._layouts.active
        if active:
            self._select_layout(active)
            return
        self._applying_until = time.monotonic() + 1.0
        if self._apply_layout_snapshot(self._last_loaded_layout):
            self.statusBar().showMessage("Reverted to the layout loaded at startup", 3000)
            self._mark_layout_dirty()
        else:
            self.statusBar().showMessage("No saved layout to revert to — choose Default", 4000)

    # Backwards-compatible names.
    _snap_default_layout = _revert_layout
    _reset_layout = _reset_to_default_layout

    def _save_layout_to_file(self) -> None:
        """Export the arrangement on screen to a JSON file."""
        active = self._layouts.active if self._layouts.active != DEFAULT_NAME else ""
        base = active or f"dashboard_layout_{self._kind}"
        path_str, _ = QFileDialog.getSaveFileName(self, "Export layout", f"{base}.json", "Layout JSON (*.json)")
        if not path_str:
            return
        path = Path(path_str)
        try:
            payload = {"kind": self._kind, "host_ip": self._host_ip, "name": active,
                       **self._capture_snapshot().to_json()}
            path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            self.statusBar().showMessage(f"Layout exported to {path}", 5000)
        except Exception as exc:
            _LOG.exception("Export layout failed")
            QMessageBox.warning(self, "Export failed", f"Could not write {path}:\n{exc!r}")

    def _load_layout_from_file(self) -> None:
        """Import a JSON layout file: apply it and add it to the saved layouts."""
        path_str, _ = QFileDialog.getOpenFileName(self, "Import layout", "", "Layout JSON (*.json)")
        if not path_str:
            return
        path = Path(path_str)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            snap = LayoutSnapshot.from_json(payload)
        except Exception as exc:
            _LOG.exception("Import layout failed")
            QMessageBox.warning(self, "Import failed", f"Could not read {path}:\n{exc!r}")
            return
        kind = payload.get("kind")
        if kind and kind != self._kind:
            reply = QMessageBox.question(
                self, "Different dashboard",
                f"{path.name} was saved from the {kind} dashboard, not this one ({self._kind}).  Apply it anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        self._remember_for_undo()
        if not self._apply_named_snapshot(snap):
            QMessageBox.warning(self, "Import failed", f"Qt rejected the dock state in {path.name}.")
            return
        name = self._layouts.unique_name(payload.get("name") or path.stem)
        self._layouts.put(name, snap)
        self._layouts.active = name
        self._layouts.modified = False
        self._refresh_layout_picker()
        self.statusBar().showMessage(f"Imported {path.name} as layout '{name}'", 5000)

    # ------------------------------------------------------------------
    # Tools
    # ------------------------------------------------------------------

    def _open_log_folder(self) -> None:
        log_dir = active_log_dir()
        if log_dir is None:
            QMessageBox.warning(self, "No log folder", "Log folder is not configured.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(log_dir)))

    def _show_recent_errors(self) -> None:
        """Raise the Log panel with the warnings-and-errors preset, or fall back to a dialog."""
        log_panel_dock = self._by_id.get("_log")
        if self._log_panel is not None and log_panel_dock is not None:
            self._panel_action_triggered(log_panel_dock, True)
            try:
                self._log_panel.show_errors_only()
            except Exception:
                pass
            return
        log_dir = active_log_dir()
        if log_dir is None:
            QMessageBox.warning(self, "No log folder", "Log folder is not configured.")
            return
        candidates = list(Path(log_dir).glob("*.log"))
        if not candidates:
            QMessageBox.information(self, "Recent errors", "No log files found.")
            return
        target = max(candidates, key=lambda p: p.stat().st_mtime)
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            QMessageBox.warning(self, "Read failed", f"Could not read {target}:\n{exc!r}")
            return
        lines = [ln for ln in text.splitlines() if any(lvl in ln for lvl in ("WARNING", "ERROR", "CRITICAL"))]
        msg = QMessageBox(self)
        msg.setWindowTitle(f"Recent errors - {target.name}")
        msg.setIcon(QMessageBox.Icon.Information)
        msg.setText(f"Last warning/error/critical lines in {target.name}:")
        msg.setDetailedText("\n".join(lines[-80:]) or "(no warnings/errors)")
        msg.exec()

    # ------------------------------------------------------------------
    # Body realization
    # ------------------------------------------------------------------

    def _begin_realization(self) -> None:
        # 1. Warm heavy imports on a background thread.
        modules: list[str] = []
        for pl in self._placements:
            modules.extend(pl.warm_imports)
        if modules:
            self._warmer = _ImportWarmer(modules, parent=self)
            self._warmer.start()

        # 2. Queue the bodies that must exist now: eager ones, then everything
        #    currently visible on screen.  Hidden / tabbed-behind panels wait
        #    for their first visibilityChanged(True).
        eager = [pl.panel for pl in self._placements if pl.realize_eagerly]
        visible = [p for p in self._panels
                   if p not in eager and not p.isHidden() and not p.visibleRegion().isEmpty()]
        for p in eager + visible:
            if not p.is_realized() and p.has_body_factory() and p not in self._realize_queue:
                self._realize_queue.append(p)
        self._realize_total = len(self._realize_queue)
        self._realize_done = 0
        if not self._realize_queue:
            self._finish_startup_realization()
            return
        QTimer.singleShot(0, self._realize_next)

    def _realize_next(self) -> None:
        if not self._realize_queue:
            if self._startup_realization:
                self._finish_startup_realization()
            else:
                if self._reapply_state is not None:
                    # A layout applied while these bodies were placeholders.
                    state, self._reapply_state = self._reapply_state, None
                    self._applying_until = time.monotonic() + 1.0
                    self._guarded_restore(None, state)
                self._auto_check_fit()
            return
        panel = self._realize_queue.popleft()
        self._realize_done += 1
        if self._startup_realization:
            self.statusBar().showMessage(
                f"Loading {self._realize_done}/{self._realize_total}: {panel.label}…")
        try:
            panel.realize_body()
        except Exception:
            _LOG.exception("Unexpected error realizing panel %s", panel.panel_id)
        QTimer.singleShot(self.REALIZE_STAGGER_MS, self._realize_next)

    def _ensure_realized(self, panel: _PanelDockBase) -> None:
        if panel.is_realized() or not panel.has_body_factory():
            return
        if panel in self._realize_queue:
            return
        self._realize_queue.append(panel)
        if not self._startup_realization:
            QTimer.singleShot(0, self._realize_next)

    def _finish_startup_realization(self) -> None:
        try:
            self._restore_after_realization()
        finally:
            self._startup_realization = False
            if self._autostart_waiting:
                self._autostart_waiting = False
                QTimer.singleShot(self.AUTOSTART_SETTLE_MS, self._startup_servers)

    def _restore_after_realization(self) -> None:
        self._startup_realization = False
        # The initial restoreState() ran before bodies existed; realizing
        # them resizes docks.  Re-apply the snapshot once so the saved
        # layout actually sticks, then restore popped-out panels.
        self._applying_until = time.monotonic() + 1.0
        self._reserve_for_late_panels()
        if self._last_loaded_layout:
            self._apply_layout_snapshot(self._last_loaded_layout)
        self._restore_popped_panels()
        self._layout_ready = True
        n = sum(1 for p in self._panels if p.is_realized())
        if self._startup_note:
            self.statusBar().showMessage(self._startup_note, 30000)
        else:
            self.statusBar().showMessage(f"Ready — {n} panel(s) loaded", 5000)
        _LOG.info("startup realization complete: %d panel(s) built eagerly", n)
        self._load_kept_undo()
        QTimer.singleShot(300, self._fit_on_open)   # let the restored sizes land first

    # ------------------------------------------------------------------
    # Pop-out
    # ------------------------------------------------------------------

    def toggle_popout(self, panel: _PanelDockBase) -> None:
        if panel.is_popped_out():
            self.return_panel(panel)
        else:
            self.pop_out(panel)

    def _on_panel_top_level(self, panel: _PanelDockBase, floating: bool) -> None:
        self._mark_layout_dirty()
        # Qt unplugs a dock while its header is dragged, even a non-floatable
        # one, and can leave it floating when the drop misses every dock spot.
        # A floating panel has no way back into the dock: re-dock it.
        if floating:
            self._floated.add(panel)
            self._redock_timer.start()

    def _redock_floated(self) -> None:
        if QApplication.mouseButtons() & Qt.MouseButton.LeftButton:
            return   # still dragging
        self._redock_timer.stop()
        floated, self._floated = self._floated, set()
        for panel in floated:
            if panel.isFloating():
                panel.setFloating(False)

    def pop_out(self, panel: _PanelDockBase, geometry: Optional[QByteArray] = None) -> None:
        """Move *panel* into its own top-level window (own taskbar button).

        *geometry* places the window (a named layout's); by default it goes
        where this panel's window was last.
        """
        if panel.is_popped_out():
            return
        self._ensure_realized(panel)
        if not panel.is_realized() and panel.has_body_factory():
            # Realize synchronously: a pop-out of a placeholder is pointless.
            try:
                if panel in self._realize_queue:
                    self._realize_queue.remove(panel)
                panel.realize_body()
            except Exception:
                _LOG.exception("realize before pop-out failed for %s", panel.panel_id)
        panel.setFloating(False)
        win = PanelWindow(panel, app_id=f"{self._app_id}.{panel.panel_id}",
                          title_prefix=f"{self.windowTitle().split(' - ')[0]} — ")
        geo = geometry if geometry is not None else             self._settings.value(self._layout_key(f"popped_geometry/{panel.panel_id}"))
        if geo is not None:
            try:
                win.restoreGeometry(geo)
            except Exception:
                pass
        win.return_requested.connect(self.return_panel)
        win.installEventFilter(self)   # its moves / resizes are part of the layout
        self._popped[panel.panel_id] = win
        panel.hide()
        win.show()
        win.raise_()
        win.activateWindow()
        act = self._panel_actions.get(panel.panel_id)
        if act is not None:
            act.setChecked(True)
            act.setText(f"{panel.icon + '  ' if panel.icon else ''}{panel.label}  (popped out)")
        self._note_user_layout_change()

    def return_panel(self, panel: _PanelDockBase) -> None:
        win = self._popped.pop(panel.panel_id, None)
        if win is None:
            return
        try:
            self._settings.setValue(self._layout_key(f"popped_geometry/{panel.panel_id}"), win.saved_geometry())
        except Exception:
            pass
        win.give_back()
        panel.reattach()
        panel.show()
        panel.raise_()
        win.finish_close()
        act = self._panel_actions.get(panel.panel_id)
        if act is not None:
            act.setText(f"{panel.icon + '  ' if panel.icon else ''}{panel.label}")
            act.setChecked(True)
        self._note_user_layout_change()

    def _restore_popped_panels(self) -> None:
        raw = self._settings.value(self._layout_key("popped"))
        if not raw:
            return
        try:
            ids = json.loads(raw) if isinstance(raw, str) else list(raw)
        except Exception:
            return
        for pid in ids:
            panel = self._by_id.get(pid)
            if panel is not None:
                try:
                    self.pop_out(panel)
                except Exception:
                    _LOG.exception("could not restore popped-out panel %s", pid)

    # ------------------------------------------------------------------
    # Arrangement changes Qt has no signal for
    # ------------------------------------------------------------------

    def resizeEvent(self, ev):  # noqa: N802 - Qt API
        super().resizeEvent(ev)
        if not self.isMinimized():
            self._note_user_layout_change()

    def moveEvent(self, ev):  # noqa: N802 - Qt API
        super().moveEvent(ev)
        if not self.isMinimized():
            self._note_user_layout_change()

    def event(self, ev):  # noqa: D401 - Qt API
        # Dragging a splitter between docks is handled by QMainWindow itself
        # and emits nothing; compare the dock state across the press/release.
        etype = ev.type()
        if etype == QEvent.Type.MouseButtonPress and self._layout_ready:
            self._press_state = bytes(self.saveState())
        result = super().event(ev)
        if etype == QEvent.Type.MouseButtonRelease and self._press_state is not None:
            before, self._press_state = self._press_state, None
            if bytes(self.saveState()) != before:
                self._note_user_layout_change()
        return result

    def eventFilter(self, obj, ev):  # noqa: N802 - Qt API
        etype = ev.type()
        if etype in (QEvent.Type.Resize, QEvent.Type.Move):
            if isinstance(obj, PanelWindow):
                if not obj.isMinimized():
                    self._note_user_layout_change()
            elif etype == QEvent.Type.Resize and isinstance(obj, _PanelDockBase):
                self._mark_layout_dirty()
        elif (etype == QEvent.Type.LayoutRequest and self._late_panels
              and getattr(obj, "panel_id", None) in self._late_panels
              and self._content_loaded(obj) is not False):
            # Its growth resizes the docks and maybe the window: not the user's doing.
            self._applying_until = max(self._applying_until, time.monotonic() + 1.0)
            self._late_timer.start()
        return super().eventFilter(obj, ev)

    # ------------------------------------------------------------------
    # Close event
    # ------------------------------------------------------------------

    def closeEvent(self, ev):  # noqa: N802 - Qt-style
        remote = self._remote_close
        self._closing_now = True
        try:
            self._close_event(ev, remote)
        except Exception as exc:
            # Never out of a Qt virtual (PyQt6 can abort the process): log it,
            # keep the window open, tell the requester.
            _LOG.exception("close failed; the dashboard stays open")
            ev.ignore()
            self._layout_ready = True
            if remote is not None:
                remote.finish("error", detail=f"the close failed ({type(exc).__name__}: "
                              f"{exc}); the dashboard stays open, some servers may be "
                              "stopped")
        finally:
            progress, self._close_window = self._close_window, None
            if progress is not None:
                progress.hide()
                progress.deleteLater()
        if ev.isAccepted():
            self._network_btn.stop()
            return
        # The window stays open (Cancel close, or the close failed): a new
        # close, remote or local, may start again.
        self._closing_now = False
        self._remote_close = None
        if self._control is not None:
            self._control.clear_closing()
        self._update_remote_snapshot()

    def _close_event(self, ev, remote) -> None:
        # A remote close (kdash) reports each step to its requester.

        def report(event: str, **fields) -> None:
            if remote is not None:
                try:
                    remote.report(event, **fields)
                except Exception:
                    pass

        # Persist layout (including which panels are popped out) first.
        self._layout_ready = False
        self._save_layout()

        # Phase 1: ask every server to shut down cleanly, all at once.
        sups = list(self._supervisors.items())
        report("stopping", servers=[sid for sid, s in sups if _sup_alive(s)])
        for sid, sup in sups:
            try:
                sup.suppress_restart()
                sup.request_terminate()
            except Exception:
                _LOG.exception("request_terminate() failed for id=%s", sid)

        # Phase 2: COM-owning servers are watched in a modal until each has
        # exited (so Windows releases the serial port) or the user decides
        # to force-kill / cancel.
        com_entries: list[tuple[str, str, object]] = []
        for sid in sorted(self._com_ids):
            sup = self._supervisors.get(sid)
            if sup is None:
                continue
            try:
                alive = bool(sup.is_running())
            except Exception:
                alive = False
            if not alive:
                continue
            com_port = ""
            pnl = self._by_id.get(sid)
            if pnl is not None and pnl.header().com_button() is not None:
                com_port = pnl.header().com_button()._label
            com_entries.append((self._supervisor_labels.get(sid, sid), com_port, sup))
        com_forced: list[str] = []
        com_labels = {label for label, _c, _s in com_entries}
        other_labels = [self._supervisor_labels.get(sid, sid) for sid, s in sups if _sup_alive(s)]
        other_labels = [label for label in other_labels if label not in com_labels]
        if other_labels and not com_entries:
            self._open_close_window([], others=other_labels)
        if com_entries:
            report("com_wait", servers=[label for label, _c, _s in com_entries],
                   timeout_s=(remote.com_timeout_s if remote is not None else None))
            try:
                from waxx.util.dashboard.com_shutdown_dialog import (  # noqa: PLC0415
                    ComShutdownDialog,
                    RESULT_USER_CANCELLED,
                )
                if remote is not None:
                    dlg = ComShutdownDialog(
                        com_entries, parent=self, auto_force_after_s=remote.com_timeout_s,
                        note=f"Remote close asked for by {remote.by}.", others=other_labels)
                else:
                    dlg = ComShutdownDialog(com_entries, parent=self, others=other_labels)
                self._close_window = dlg
                dlg.exec()
                com_forced = dlg.forced_labels()
                if dlg.result_reason() == RESULT_USER_CANCELLED:
                    # Keep the dashboard open.  Servers that already honoured
                    # the shutdown request are stopped; restart from the headers.
                    self._layout_ready = True
                    ev.ignore()
                    if remote is not None:
                        _LOG.warning("remote close by %s cancelled at this PC", remote.by)
                        remote.finish("cancelled", detail="a person at the dashboard's PC "
                                      "pressed Cancel close; servers already stopped stay "
                                      "stopped",
                                      still_running=[sid for sid, s in sups if _sup_alive(s)])
                    return
            except Exception:
                _LOG.exception("ComShutdownDialog failed; falling back to fast shutdown")
            if com_forced:
                report("com_forced", servers=com_forced)

        # Phase 3: bounded collective wait, then one taskkill for survivors.
        self._close_step("begin_finishing")
        grace = max([1500] + [int(getattr(s, "graceful_stop_timeout_s", 1.5) * 1000) for _, s in sups])
        killed = shutdown_all([s for _, s in sups], grace_ms=grace)
        if killed:
            _LOG.warning("hard-killed at close: %s", killed)
        # shutdown_all lists what it tried to kill, not what died: look again.
        survivors = [sid for sid, s in sups if _sup_alive(s)]
        if survivors:
            _LOG.error("still running after the close's kills: %s", survivors)
        report("servers_stopped", hard_killed=list(killed), still_running=survivors)
        self._close_step("servers_stopped", [self._supervisor_labels.get(sid, sid) for sid in survivors])

        # Phase 4: popped-out windows, links, panel bodies.
        for pid, win in list(self._popped.items()):
            try:
                self._settings.setValue(self._layout_key(f"popped_geometry/{pid}"), win.saved_geometry())
                win.finish_close()
            except Exception:
                pass
        for link in self._links:
            try:
                link.stop()
            except Exception:
                pass
        if self._warmer is not None and self._warmer.isRunning():
            self._warmer.requestInterruption()
        for panel in self._panels:
            body = panel.body_widget()
            cleanup = getattr(body, "cleanup", None)
            if callable(cleanup):
                self._close_step("show_step", f"Closing panel: {panel.label}…")
                try:
                    cleanup()
                except Exception:
                    _LOG.exception("cleanup() failed for panel %s", panel.panel_id)
        try:
            self._settings.sync()
        except Exception:
            pass

        # Phase 5: the remote requester hears the result, then the control
        # port and its beacon go.
        if remote is not None:
            remote.finish("closed" if not survivors else "closed_with_survivors",
                          hard_killed=list(killed), com_forced=com_forced,
                          still_running=survivors)
        ctl, self._control = self._control, None
        if ctl is not None:
            try:
                ctl.stop()
            except Exception:
                _LOG.exception("remote control stop failed")
        super().closeEvent(ev)
        if remote is not None:
            self._exit_app_after_remote_close()

    def _open_close_window(self, com_entries, **kwargs) -> None:
        """The close's progress window, for a close with no COM server to wait for."""
        try:
            from waxx.util.dashboard.com_shutdown_dialog import ComShutdownDialog  # noqa: PLC0415
            self._close_window = ComShutdownDialog(com_entries, parent=self, **kwargs)
        except Exception:
            _LOG.exception("no progress window for this close")

    def _close_step(self, method: str, *args) -> None:
        """Tell the close's progress window what is happening; never stops the close."""
        if self._close_window is None:
            return
        try:
            getattr(self._close_window, method)(*args)
        except Exception:
            _LOG.exception("close progress: %s failed", method)

    def _exit_app_after_remote_close(self) -> None:
        """Leave every event loop, a modal one left open included (a
        QMessageBox someone had up when the close arrived)."""
        app = QApplication.instance()
        if app is not None:
            QTimer.singleShot(0, lambda: app.exit(0))


def _sup_alive(sup) -> bool:
    try:
        return bool(sup.is_running())
    except Exception:
        return False


__all__ = ["DashboardMainWindow", "PanelPlacement", "dashboard_icon"]
