"""Progress window of a dashboard close: every server, then the panels.

The part that waits is about the COM-managing servers.

When the dashboard window is closed, supervisors whose ``ServerSpec`` has a
non-empty ``com_label`` are prioritized: we send each a CTRL_BREAK (so the
child's ``SIGINT`` handler runs and the COM port releases cleanly) and then
block the close event behind this dialog.

The dialog:

* Lists each COM server in a small grid: ``label | COM port | status | elapsed``.
* Polls each supervisor's ``is_running()`` every 200 ms.
* Tails the last few lines from each supervisor's ``log_line`` signal so
  the user can see exactly what each child is doing.
* Offers ``Force kill remaining`` and ``Cancel close`` buttons.
* Resolves with one of :data:`RESULT_ALL_CLOSED`, :data:`RESULT_USER_FORCED`,
  :data:`RESULT_USER_CANCELLED`.

The dialog blocks indefinitely by default — the user explicitly drives any
escalation.  This mirrors the lab requirement: never give up on a clean COM
release without user consent.  The one exception is a remote close
(``kdash close``): the person who sent it consented, nobody may be at this PC
to press a button, so ``auto_force_after_s`` force-kills what is left after
that long (shown counting down; "Cancel close" still works until then).

After that wait the window stays up without buttons (``begin_finishing``):
the servers with no clean stop of their own are ended, then the panels are
closed, each named while it is under way.  Those steps block the GUI thread,
so each change is painted at once.
"""

from __future__ import annotations

import logging
import sys
import time
from collections import deque
from typing import Iterable

from PyQt6.QtCore import QEventLoop, Qt, QTimer
from PyQt6.QtGui import QCloseEvent
from PyQt6.QtWidgets import (
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)


from waxx.util.dashboard import theme

_LOG = logging.getLogger("waxx.dashboard.com_shutdown_dialog")

RESULT_ALL_CLOSED = "all_closed"
RESULT_USER_FORCED = "user_forced"
RESULT_USER_CANCELLED = "user_cancelled"


_STATUS_TERMINATING = "terminating…"
_STATUS_CLOSED = "closed"
_STATUS_FORCED = "force-killed"
_STATUS_WAITING = "waiting"
_STATUS_STOPPING = "stopping…"
_STATUS_STOPPED = "stopped"
_STATUS_STILL_RUNNING = "still running"


def _keep_painting_while_busy() -> None:
    """Windows covers a window whose program has not answered for 5 s with a
    frozen "Not Responding" copy; switch that off for the rest of this process,
    which is closing."""
    if sys.platform != "win32":
        return
    try:
        import ctypes  # noqa: PLC0415
        ctypes.windll.user32.DisableProcessWindowsGhosting()
    except Exception:
        _LOG.debug("could not switch off window ghosting", exc_info=True)


class ComShutdownDialog(QDialog):
    """Modal dialog that blocks dashboard close until COM servers exit."""

    POLL_INTERVAL_MS = 200
    LOG_TAIL_LINES = 200

    def __init__(self, supervisors: Iterable[tuple[str, str, object]], parent=None, *,
                 auto_force_after_s: float | None = None, note: str = "",
                 others: Iterable[str] = ()):
        """
        Parameters
        ----------
        supervisors:
            Iterable of ``(label, com_port, supervisor)`` triples — one per
            COM-managing server still alive at close.  ``supervisor`` must
            expose ``is_running()``, ``force_kill()``, and a ``log_line``
            Qt signal that emits ``str``.
        auto_force_after_s:
            None (default): wait for the user.  A number: force-kill the
            remaining servers after that many seconds (remote close).
        note:
            An extra line at the top (who asked for a remote close).
        others:
            Labels of the servers that are stopped after the COM ones.
        """
        super().__init__(parent)
        self._auto_force_after_s = (None if auto_force_after_s is None
                                    else max(0.0, float(auto_force_after_s)))
        self._note = str(note or "")
        self._others = list(others)
        self._other_labels: dict[str, QLabel] = {}
        self._loop: QEventLoop | None = None
        self._forced_labels: list[str] = []
        self.setWindowTitle("Closing the dashboard…")
        self.setModal(True)
        self.setMinimumWidth(560)
        # Disable the system close button: the user must use one of the
        # explicit buttons so we always know what they intended.
        self.setWindowFlag(Qt.WindowType.WindowCloseButtonHint, False)
        self.setWindowFlag(Qt.WindowType.WindowContextHelpButtonHint, False)

        self._result = RESULT_ALL_CLOSED  # default if all exit cleanly
        self._sups: list[tuple[str, str, object]] = list(supervisors)
        self._status_labels: dict[int, QLabel] = {}
        self._elapsed_labels: dict[int, QLabel] = {}
        self._final_status: dict[int, str] = {}
        self._t0 = time.monotonic()
        self._log_tail: deque[str] = deque(maxlen=self.LOG_TAIL_LINES)

        self._build_ui()
        self._wire_signals()

        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(self.POLL_INTERVAL_MS)
        self._poll_timer.timeout.connect(self._poll)
        self._poll_timer.start()
        # Run one poll immediately in case the supervisors already exited
        # before the dialog managed to show.
        QTimer.singleShot(0, self._poll)

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def result_reason(self) -> str:
        """One of ``RESULT_*`` constants once :meth:`exec` returns."""
        return self._result

    def forced_labels(self) -> list[str]:
        """Labels of the servers this dialog force-killed."""
        return list(self._forced_labels)

    def exec(self) -> int:
        """Wait for the COM servers.  Unlike ``QDialog.exec`` the window stays
        on screen afterwards, unless the close was cancelled."""
        self._loop = QEventLoop()
        self.show()
        try:
            self._loop.exec()
        finally:
            self._loop = None
        return self.result()

    def done(self, code: int) -> None:
        if self._loop is None:
            super().done(code)
            return
        self.setResult(code)
        if code != QDialog.DialogCode.Accepted:
            self.hide()
        self._loop.quit()

    def begin_finishing(self) -> None:
        """The COM servers are done (or there were none): no more buttons, and
        the other servers are being stopped."""
        _keep_painting_while_busy()
        self._poll_timer.stop()
        self._cancel_btn.hide()
        self._force_btn.hide()
        self._countdown.hide()
        for label in self._other_labels.values():
            label.setText(_STATUS_STOPPING)
        self._step.setText("Stopping the servers…")
        self._step.show()
        if not self.isVisible():
            self.show()
        self._paint_now()

    def servers_stopped(self, still_running: Iterable[str] = ()) -> None:
        left = set(still_running)
        for name, label in self._other_labels.items():
            bad = name in left
            label.setText(_STATUS_STILL_RUNNING if bad else _STATUS_STOPPED)
            label.setStyleSheet(f"color: {theme.ERR if bad else theme.OK}; font-weight: 600;")
        self._paint_now()

    def show_step(self, text: str) -> None:
        self._step.setText(text)
        self._paint_now()

    def _paint_now(self) -> None:
        # No event loop runs in these steps, and running one here would let
        # timers and replies reach panels that are already closed.
        self.layout().activate()
        self.repaint()

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(8)

        header = QLabel(
            "Stopping the servers.  Do not unplug devices.\n"
            "This window closes by itself when everything has stopped."
        )
        header.setWordWrap(True)
        root.addWidget(header)
        if self._note:
            note = QLabel(self._note)
            note.setWordWrap(True)
            note.setStyleSheet(f"color: {theme.WARN}; font-weight: 600;")
            root.addWidget(note)
        self._countdown = QLabel("")
        self._countdown.setVisible(self._auto_force_after_s is not None)
        root.addWidget(self._countdown)

        grid_host = QVBoxLayout()
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        grid.setVerticalSpacing(4)
        # Header row
        for col, text in enumerate(("Server", "COM", "Status", "Elapsed")):
            lbl = QLabel(f"<b>{text}</b>")
            grid.addWidget(lbl, 0, col)
        for row, (label, com_port, _sup) in enumerate(self._sups, start=1):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(QLabel(com_port or "—"), row, 1)
            status_lbl = QLabel(_STATUS_TERMINATING)
            elapsed_lbl = QLabel("0.0 s")
            grid.addWidget(status_lbl, row, 2)
            grid.addWidget(elapsed_lbl, row, 3)
            self._status_labels[row - 1] = status_lbl
            self._elapsed_labels[row - 1] = elapsed_lbl
        for row, label in enumerate(self._others, start=len(self._sups) + 1):
            grid.addWidget(QLabel(label), row, 0)
            status_lbl = QLabel(_STATUS_WAITING)
            grid.addWidget(status_lbl, row, 2)
            self._other_labels[label] = status_lbl
        grid_host.addLayout(grid)
        root.addLayout(grid_host)

        self._step = QLabel("")
        self._step.hide()
        root.addWidget(self._step)

        # Live log tail.
        self._log_view = QPlainTextEdit(self)
        self._log_view.setReadOnly(True)
        self._log_view.setMaximumBlockCount(self.LOG_TAIL_LINES)
        self._log_view.setPlaceholderText("Waiting for server output…")
        self._log_view.setMinimumHeight(140)
        root.addWidget(self._log_view, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        self._cancel_btn = QPushButton("Cancel close")
        self._cancel_btn.setToolTip(
            "Keep the dashboard open.  Note: any server that already received "
            "the shutdown signal will stay stopped — restart manually if "
            "needed."
        )
        self._cancel_btn.clicked.connect(self._on_cancel)
        btn_row.addWidget(self._cancel_btn)

        self._force_btn = QPushButton("Force kill remaining")
        self._force_btn.setToolTip(
            "Hard-kill any COM server that hasn't exited yet.  May leave a "
            "serial port held until Windows releases it."
        )
        self._force_btn.clicked.connect(self._on_force_kill)
        btn_row.addWidget(self._force_btn)
        root.addLayout(btn_row)

    def _wire_signals(self) -> None:
        for _label, _com, sup in self._sups:
            sig = getattr(sup, "log_line", None)
            if sig is None:
                continue
            try:
                sig.connect(self._on_log_line)
            except Exception:
                _LOG.exception("could not connect log_line for %r", getattr(sup, "server_id", "?"))

    # ------------------------------------------------------------------
    # Polling / state
    # ------------------------------------------------------------------

    def _poll(self) -> None:
        elapsed_total = time.monotonic() - self._t0
        all_done = True
        for idx, (_label, _com, sup) in enumerate(self._sups):
            running = True
            try:
                running = bool(sup.is_running())
            except Exception:
                running = False
            elapsed_lbl = self._elapsed_labels.get(idx)
            if elapsed_lbl is not None and idx not in self._final_status:
                elapsed_lbl.setText(f"{elapsed_total:.1f} s")
            if running:
                all_done = False
            else:
                if idx not in self._final_status:
                    self._final_status[idx] = _STATUS_CLOSED
                    status_lbl = self._status_labels.get(idx)
                    if status_lbl is not None:
                        status_lbl.setText(_STATUS_CLOSED)
                        status_lbl.setStyleSheet(f"color: {theme.OK}; font-weight: 600;")
        if all_done:
            self._poll_timer.stop()
            self._result = RESULT_ALL_CLOSED
            self.accept()
            return
        if self._auto_force_after_s is not None:
            left = self._auto_force_after_s - elapsed_total
            if left <= 0:
                _LOG.warning("remote close: COM servers still running after %.0f s; "
                             "force-killing them", self._auto_force_after_s)
                self._on_force_kill()
            else:
                self._countdown.setText(f"Remaining servers are force-killed in {left:.0f} s.")

    def _on_log_line(self, line: str) -> None:
        try:
            self._log_view.appendPlainText(line)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_force_kill(self) -> None:
        for idx, (label, _com, sup) in enumerate(self._sups):
            try:
                if sup.is_running():
                    sup.force_kill(wait_ms=200)
                    self._forced_labels.append(label)
                    self._final_status[idx] = _STATUS_FORCED
                    status_lbl = self._status_labels.get(idx)
                    if status_lbl is not None:
                        status_lbl.setText(_STATUS_FORCED)
                        status_lbl.setStyleSheet(f"color: {theme.PENDING}; font-weight: 600;")
            except Exception:
                _LOG.exception("force_kill failed for %r", getattr(sup, "server_id", "?"))
        self._poll_timer.stop()
        self._result = RESULT_USER_FORCED
        self.accept()

    def _on_cancel(self) -> None:
        self._poll_timer.stop()
        self._result = RESULT_USER_CANCELLED
        self.reject()

    def closeEvent(self, ev: QCloseEvent) -> None:  # noqa: N802 - Qt API
        # Map any stray close (e.g. Alt+F4) to "cancel" so callers never
        # mistake an X-close for a successful shutdown.
        if self._result == RESULT_ALL_CLOSED and any(
            idx not in self._final_status for idx in range(len(self._sups))
        ):
            self._result = RESULT_USER_CANCELLED
        super().closeEvent(ev)


__all__ = [
    "ComShutdownDialog",
    "RESULT_ALL_CLOSED",
    "RESULT_USER_FORCED",
    "RESULT_USER_CANCELLED",
]
