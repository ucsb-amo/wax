"""PyQt6 GUI for Precilaser remote monitoring and control."""

from __future__ import annotations

import logging
import math
import sys
from typing import Any

from PyQt6.QtCore import Qt, QRunnable, QThreadPool, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QIcon, QPainter, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from waxx.util.dashboard.restyle import set_style, set_tooltip
from waxx.util.dashboard.whats_this import set_help
from waxx.util.guis.precilaser.precilaser_gui_client import PrecilaserGuiClient


LOGGER = logging.getLogger("precilaser_gui")
LOGGER.setLevel(logging.INFO)


class _BgCall(QRunnable):
    """Run a callable on QThreadPool; report via callback. Used so the GUI
    thread never blocks on the periodic snapshot/log round-trip."""

    def __init__(self, func, on_done) -> None:
        super().__init__()
        self.setAutoDelete(True)
        self._func = func
        self._on_done = on_done

    def run(self) -> None:  # noqa: D401
        try:
            res = self._func()
        except BaseException as exc:  # noqa: BLE001
            self._on_done(None, exc)
            return
        self._on_done(res, None)


def create_emoji_icon(emoji: str) -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128):
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)

        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        font = QFont()
        font.setPixelSize(max(12, int(size * 0.8)))
        painter.setFont(font)
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, emoji)
        painter.end()

        icon.addPixmap(pixmap)

    return icon


class StatusDot(QPushButton):
    """Compact pill indicator, sized to sit several-across in one row.

    Short label + short state text, centred, at a fixed 20 px height, so a
    whole row of indicators costs about what one indicator used to.  The
    long form (and any click hint) lives in the tooltip.
    """

    _HEIGHT = 20

    def __init__(
        self,
        label: str,
        on_color: str = "#1f9d55",
        off_color: str = "#d64545",
        on_text: str = "OK",
        off_text: str = "NOT OK",
        tooltip: str = "",
        parent=None,
    ):
        super().__init__(parent)
        self.label_text = label
        self.on_color = QColor(on_color)
        self.off_color = QColor(off_color)
        self.on_text = on_text
        self.off_text = off_text
        self.tooltip_text = tooltip
        self._preferred_width: int | None = None
        self.is_on = False
        self.setEnabled(False)
        self.setFixedHeight(self._HEIGHT)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        # A text-derived minimum width would hold the indicator row wider
        # than the dock and clip it; let the pill shrink instead, so the
        # grid can actually re-flow to fewer columns.
        self.setMinimumWidth(1)
        self._update_color()

    def preferred_width(self) -> int:
        """Widest this pill wants to be, over both its ON and OFF texts.

        Measured once and cached: the label and the two state strings never
        change, and re-measuring on every resize would both churn the
        layout and let the column count flip as the status flips.
        """
        if self._preferred_width is None:
            restore = self.text()
            widths = []
            for state_text in (self.on_text, self.off_text):
                self.setText(f"{self.label_text} {state_text}")
                widths.append(self.sizeHint().width())
            self.setText(restore)
            self._preferred_width = max(widths)
        return self._preferred_width

    def set_status(self, is_on):
        """True: on, False: off, None: not known (grey "?")."""
        self.is_on = None if is_on is None else bool(is_on)
        self._update_color()

    def _update_color(self):
        if self.is_on is None:
            color = QColor("#6c757d")
            state_text = "?"
        elif self.is_on:
            color = self.on_color
            state_text = self.on_text
        else:
            color = self.off_color
            state_text = self.off_text
        self.setText(f"{self.label_text} {state_text}")
        hint = f" \u2014 {self.tooltip_text}" if self.tooltip_text else ""
        shown = "unknown, no connection to the laser" if self.is_on is None else state_text
        set_tooltip(self, f"{self.label_text}: {shown}{hint}")
        # Called on every 500 ms snapshot: restyle only on a state change.
        set_style(
            self,
            f"background-color: {color.name()}; color: #ffffff; border-radius: 9px; "
            f"padding: 1px 6px; font-weight: 700; font-size: 10px; text-align: center;",
        )


class PrecilaserControlGUI(QMainWindow):
    # Cross-thread plumbing for the background snapshot/log fetcher.
    _remote_state_ready = pyqtSignal(object, object)   # (snapshot, logs_payload|None)
    _remote_state_failed = pyqtSignal(str)

    def __init__(self):
        super().__init__()
        self.client: PrecilaserGuiClient | None = None
        self._window_icon = create_emoji_icon("💀")
        self.setWindowIcon(self._window_icon)
        app = QApplication.instance()
        if app is not None:
            app.setWindowIcon(self._window_icon)
        self._next_log_index = 0
        self._last_remote_error: str | None = None
        self._laser_enabled = False
        self._stability_enabled = False
        self._ramp_up_endpoint_a = 9.5
        self._remote_poll_in_flight = False
        self._remote_connect_in_flight = False

        self.setWindowTitle("Precilaser Control")
        self.resize(1080, 760)
        self._apply_theme()

        root = QWidget()
        self.setCentralWidget(root)
        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(5, 4, 5, 4)
        root_layout.setSpacing(5)

        dashboard_layout = QVBoxLayout()
        dashboard_layout.setSpacing(5)

        # All boxes/dropdowns vertically stacked so the panel can compress
        # horizontally to almost any width.
        try:
            from waxx.util.dashboard.widgets import CollapsibleGroupBox  # noqa: PLC0415
        except Exception:
            CollapsibleGroupBox = None  # type: ignore

        self.status_panel = self._create_status_panel()
        self.telemetry_panel = self._create_telemetry_panel()
        # Laser indicators are now always visible (not buried in a dropdown).
        dashboard_layout.addWidget(self.status_panel)
        # Current (editable) and Controls (buttons) live side-by-side as
        # always-visible groups — mirrors the ALS panel structure.
        self.current_panel = self._create_current_panel()
        dashboard_layout.addWidget(self.current_panel)
        self.control_panel = self._create_control_panel()
        dashboard_layout.addWidget(self.control_panel)
        # Telemetry and Logs sit under separate collapsible dropdowns so
        # each can be expanded independently — matches the ALS panel.
        log_box = self._create_log_panel()
        if CollapsibleGroupBox is not None:
            telem_wrap = CollapsibleGroupBox(
                "Telemetry",
                expanded=False,
                scrollable=True,
                max_expanded_height=240,
            )
            telem_wrap.addWidget(self.telemetry_panel)
            dashboard_layout.addWidget(telem_wrap)
            self.telem_wrap = telem_wrap
            set_help(telem_wrap,
                "Readings from inside the laser: light detectors (\"PD\"), temperatures in °C "
                "(\"T\") and the current in each stage (\"ISET_RT\"). You need them only when "
                "a warning light or the output looks wrong.",
                title="Telemetry")

            log_wrap = CollapsibleGroupBox(
                "Logs",
                expanded=False,
                scrollable=True,
                max_expanded_height=220,
            )
            log_wrap.addWidget(log_box)
            dashboard_layout.addWidget(log_wrap, 1)
            self.log_wrap = log_wrap
            set_help(log_wrap,
                "Says whether a ramp is running and lists what the laser's program has done, "
                "including errors. Open it to follow a ramp step by step.",
                title="Logs")
        else:
            dashboard_layout.addWidget(self.telemetry_panel)
            dashboard_layout.addWidget(log_box, 1)
            self.telem_wrap = self.telemetry_panel
            self.log_wrap = log_box

        dashboard_layout.addStretch()

        root_layout.addLayout(dashboard_layout)

        self.statusBar().showMessage("Ready")

        # Cross-thread completion signals from the background fetcher.
        self._remote_state_ready.connect(self._on_remote_state_ready)
        self._remote_state_failed.connect(self._on_remote_state_failed)

        self.status_timer = QTimer(self)
        self.status_timer.timeout.connect(self._sync_remote_state)
        self.status_timer.start(500)

    def _apply_theme(self):
        # Dark theme matched to the kexp dashboard chrome (#2b2b2b).
        # See als_control_gui._apply_theme for the matching palette.
        self.setStyleSheet(
            """
            QMainWindow, QWidget {
                background: transparent;
                color: #d8d8d8;
                font-family: 'Segoe UI';
            }
            QGroupBox {
                border: 1px solid #4a4a4a;
                border-radius: 8px;
                margin-top: 9px;
                padding: 6px 6px 5px 6px;
                background: #323232;
                font-size: 11px;
                font-weight: 600;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                subcontrol-position: top left;
                left: 10px;
                padding: 0 5px;
                color: #9aa3a8;
                font-size: 10px;
                font-weight: 600;
                letter-spacing: 0.04em;
            }
            QPushButton {
                background: #3d6b78;
                color: #f1f3f4;
                border: 1px solid #4f8896;
                border-radius: 5px;
                padding: 3px 8px;
                font-size: 11px;
                font-weight: 600;
            }
            QPushButton:hover {
                background: #4d8294;
                border-color: #6aa3b3;
            }
            QPushButton:pressed {
                background: #355b66;
            }
            QPushButton:disabled {
                background: #2f3a3d;
                color: #6a7479;
                border-color: #3a4347;
            }
            QLineEdit {
                background: #2a2a2a;
                color: #e0e0e0;
                border: 1px solid #555;
                border-radius: 5px;
                padding: 3px 6px;
                font-size: 12px;
                selection-background-color: #4d8294;
            }
            QLineEdit:focus { border: 1px solid #6aa3b3; }
            QCheckBox {
                spacing: 6px;
                color: #aab1b5;
                font-weight: 500;
            }
            QCheckBox::indicator {
                width: 13px; height: 13px;
                border: 1px solid #6a6a6a;
                border-radius: 3px;
                background: #2a2a2a;
            }
            QCheckBox::indicator:checked {
                background: #4d8294;
                border-color: #6aa3b3;
            }
            QPlainTextEdit {
                background: #262626;
                border: 1px solid #4a4a4a;
                border-radius: 6px;
                padding: 6px;
                color: #c8c8c8;
                font-family: Consolas;
                font-size: 11px;
                selection-background-color: #4d8294;
            }
            QStatusBar {
                background: transparent;
                color: #8a949a;
            }
            """
        )

    def _create_current_panel(self) -> QGroupBox:
        """Editable working-current display.  Edit checkbox sits on the
        QGroupBox title strip itself — not inside the box — to save
        vertical space.  Mirrors the ALS "Power" group.
        """
        box = QGroupBox("Current")
        set_help(box,
            "The current driving the laser, added up over its three stages. To set it, click "
            "\"Edit\", type a value and press Enter; the laser jumps there. Always type your "
            "own value: the sum already in the box may be higher than you want.",
            title="Current")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(6, 2, 6, 3)
        layout.setSpacing(2)

        self.current_edit_checkbox = QCheckBox("Edit", box)
        self.current_edit_checkbox.setChecked(False)
        self.current_edit_checkbox.stateChanged.connect(self._on_current_edit_toggled)
        # Style as a pill-shaped toggle button so it reads as clickable
        # rather than a passive form control.
        self.current_edit_checkbox.setCursor(Qt.CursorShape.PointingHandCursor)
        self.current_edit_checkbox.setStyleSheet(
            "QCheckBox {"
            " background: #3d6b78; color: #f1f3f4;"
            " border: 1px solid #4f8896; border-radius: 9px;"
            " padding: 2px 10px; font-weight: 700; font-size: 11px;"
            " letter-spacing: 0.04em;"
            "}"
            "QCheckBox:hover { background: #4d8294; border-color: #6aa3b3; }"
            "QCheckBox:checked {"
            " background: #c87a3d; border-color: #e8a87c; color: #fff;"
            "}"
            "QCheckBox:checked:hover { background: #d68a4d; }"
            "QCheckBox::indicator { width: 0px; height: 0px; margin: 0; }"
        )
        self._current_edit_anchor = box
        box.installEventFilter(self)

        self.current_display_label = QLabel("-- A")
        self.current_display_label.setStyleSheet(
            "font-size: 26px; font-weight: 800; color: #5fb6c8; padding: 0px; margin: 0px;"
        )
        self.current_display_label.setContentsMargins(0, 0, 0, 0)
        self.current_display_label.setMinimumHeight(0)
        self.current_display_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        # Keep the big readout vertically centred when the box grows.
        layout.addStretch()
        layout.addWidget(self.current_display_label)

        self.current_input = QLineEdit()
        self.current_input.setStyleSheet(
            "font-size: 20px; font-weight: 700; color: #5fb6c8; padding: 1px;"
        )
        self.current_input.setMinimumHeight(0)
        self.current_input.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        self.current_input.setPlaceholderText("A")
        self.current_input.returnPressed.connect(self._submit_working_current)
        layout.addWidget(self.current_input)

        self.current_submit_hint = QLabel("ENTER to submit")
        self.current_submit_hint.setStyleSheet("font-size: 9px; color: #8a949a;")
        self.current_submit_hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.current_submit_hint)
        layout.addStretch()

        self._update_current_edit_mode()
        return box

    def _create_control_panel(self) -> QGroupBox:
        box = QGroupBox("Controls")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(6, 2, 6, 3)
        layout.setSpacing(4)

        # Laser enable/disable is handled by clicking the Laser Enable
        # status dot in the status panel (no separate button needed).

        seq_row = QHBoxLayout()
        seq_row.setSpacing(4)
        self.startup_button = QPushButton("Ramp On")
        set_help(self.startup_button,
            "The normal way to turn the laser on. It raises the current in small steps to the "
            "value set under \"⚙\", then steadies the power. It starts right away, without "
            "asking.",
            title="Ramp On")
        self.startup_button.clicked.connect(self._start_startup)
        seq_row.addWidget(self.startup_button)

        self.shutdown_button = QPushButton("Ramp Off")
        set_help(self.shutdown_button,
            "The normal way to turn the laser off. It lowers the current to zero in small "
            "steps, then switches the laser off. It starts right away, without asking, and the "
            "light sheet goes away.",
            title="Ramp Off")
        self.shutdown_button.clicked.connect(self._start_shutdown)
        seq_row.addWidget(self.shutdown_button)

        self.interrupt_button = QPushButton("Interrupt")
        set_help(self.interrupt_button,
            "Stops the ramp in progress. The current stays wherever it had got to, so follow "
            "up with \"Ramp On\" or \"Ramp Off\". The button is there only during a ramp.",
            title="Interrupt")
        self.interrupt_button.clicked.connect(self._interrupt_sequence)
        seq_row.addWidget(self.interrupt_button)
        self.interrupt_button.hide()

        # Settings cog — opens a dialog to edit the server-side turn-on ramp
        # endpoint (Amps).  Sits inline with the startup/shutdown buttons.
        self.settings_button = QPushButton("⚙")
        set_help(self.settings_button,
            "Sets the current, in amps, that \"Ramp On\" goes up to. It is saved for everyone, "
            "starting with the next ramp. The laser does not change now.",
            title="⚙ (Settings)")
        self.settings_button.setToolTip("Settings (ramp-up endpoint)")
        self.settings_button.setFixedWidth(26)
        self.settings_button.clicked.connect(self._open_settings)
        seq_row.addWidget(self.settings_button)

        layout.addLayout(seq_row)

        # The sequence-state label now lives in the Logs dropdown so the
        # always-visible Controls box stays compact; create it here only
        # if the log panel hasn't already been built.
        if not hasattr(self, "sequence_state_value"):
            self.sequence_state_value = QLabel("Sequence: IDLE")
            self.sequence_state_value.setStyleSheet("font-size: 11px; font-weight: 700;")

        return box

    def _create_status_panel(self) -> QGroupBox:
        box = QGroupBox("Status")
        layout = QVBoxLayout(box)
        layout.setSpacing(3)
        layout.setContentsMargins(6, 2, 6, 3)

        # Server / serial buttons kept as orphan widgets (so existing
        # callbacks and setText() calls still work) but not added to the
        # layout - the dashboard server panel header already shows server
        # reachability and the COM-port LED.
        self.server_conn_button = QPushButton("Server: searching\u2026")
        self.server_conn_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self.server_conn_button.clicked.connect(self._retry_server_connection)
        self.server_conn_button.setVisible(False)

        self.connection_state_value = QLabel("DISCONNECTED")
        self.connection_state_value.setStyleSheet("font-size: 12px; font-weight: 700;")
        self.connection_state_value.setVisible(False)

        self.serial_connect_button = QPushButton("Connect Serial")
        self.serial_connect_button.clicked.connect(self._toggle_serial_connection)
        self.serial_connect_button.setVisible(False)
        self._update_connection_button("DISCONNECTED")

        self.pd_ok_dot = StatusDot("PD", off_text="FAULT")
        self.temp_ok_dot = StatusDot("TEMP", off_text="FAULT")
        for part in (self.pd_ok_dot, self.temp_ok_dot):
            set_help(part,
                "The laser's own warning lights: \"PD\" for its internal light detectors and "
                "\"TEMP\" for its temperature. Clicking does nothing. If one says \"FAULT\", "
                "find out why before you turn the laser on.",
                title="PD / TEMP",
                colors="Green OK, red FAULT, gray \"?\" unknown because the laser is not "
                       "connected.")
        self.laser_enable_dot = StatusDot(
            "LASER",
            on_text="ON",
            off_text="OFF",
            tooltip="click to toggle the laser enable",
        )
        set_help(self.laser_enable_dot,
            "Shows whether the laser is switched on. Clicking switches the real laser right "
            "away, without asking and without changing the current gently. Normally use \"Ramp "
            "On\" and \"Ramp Off\" instead.",
            title="LASER",
            colors="Green ON, red OFF, gray \"?\" unknown because the laser is not connected.")
        self.laser_enable_dot.setEnabled(True)
        self.laser_enable_dot.setCursor(Qt.CursorShape.PointingHandCursor)
        self.laser_enable_dot.clicked.connect(self._toggle_laser_enable)
        self.stability_dot = StatusDot(
            "STAB",
            on_color="#2b6de0",
            off_color="#8b949e",
            on_text="ON",
            off_text="OFF",
            tooltip="click to toggle power stability",
        )
        set_help(self.stability_dot,
            "A feature of the laser that keeps its output power steady. Clicking turns it on "
            "or off right away. You rarely need to: \"Ramp On\" turns it on for you and \"Ramp "
            "Off\" turns it off.",
            title="STAB",
            colors="Blue ON, gray OFF, gray \"?\" unknown because the laser is not connected.")
        self.stability_dot.setEnabled(True)
        self.stability_dot.setCursor(Qt.CursorShape.PointingHandCursor)
        self.stability_dot.clicked.connect(self._toggle_stability_mode)

        # The indicators sit in a grid that reflows between 1, 2 and 4
        # columns with the panel width (see ``_relayout_status_dots``), so a
        # normally-sized dock shows all four on a single ~20 px row instead
        # of a four-row stack.
        self._status_dots = [
            self.pd_ok_dot,
            self.temp_ok_dot,
            self.laser_enable_dot,
            self.stability_dot,
        ]
        self._status_grid = QGridLayout()
        self._status_grid.setContentsMargins(0, 0, 0, 0)
        self._status_grid.setHorizontalSpacing(4)
        self._status_grid.setVerticalSpacing(3)
        self._status_columns = 0
        layout.addLayout(self._status_grid)
        self._status_box = box
        box.installEventFilter(self)
        self._relayout_status_dots(2)

        return box

    def _status_columns_for_width(self, width: int) -> int:
        """Widest column count whose pills still fit in *width* pixels.

        Candidates are "all on one row", "two rows" and "one per row", so
        the grid never ends up with a ragged three-of-four layout.
        """
        dots = getattr(self, "_status_dots", None)
        if not dots:
            return 1
        n = len(dots)
        # Discount the group box border + padding around the grid.
        available = width - 16
        if available <= 0:
            return n
        needed = max(dot.preferred_width() for dot in dots)
        spacing = self._status_grid.horizontalSpacing()
        for cols in sorted({n, (n + 1) // 2, 1}, reverse=True):
            if cols <= 1 or available >= cols * needed + (cols - 1) * spacing:
                return cols
        return 1

    def _relayout_status_dots(self, columns: int) -> None:
        """Re-flow the indicator grid to *columns* wide.

        Cheap and idempotent: bails out when the column count is unchanged,
        which is also what stops a resize -> relayout -> resize loop.
        """
        columns = max(1, int(columns))
        if columns == self._status_columns:
            return
        self._status_columns = columns
        grid = self._status_grid
        # ``takeAt`` detaches the layout item without reparenting the
        # widget, so nothing flickers as a top-level window in between.
        while grid.count():
            grid.takeAt(0)
        for index, dot in enumerate(self._status_dots):
            grid.addWidget(dot, index // columns, index % columns)

    def _create_telemetry_panel(self) -> QWidget:
        # No outer QGroupBox title — the CollapsibleGroupBox wrapper
        # already provides the "Telemetry" label.
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)

        pd_group = QGroupBox("Laser Readings")
        pd_layout = QGridLayout(pd_group)
        pd_layout.setContentsMargins(6, 2, 6, 3)
        pd_layout.setVerticalSpacing(2)
        pd_icon = QLabel("🔆")
        pd_icon.setStyleSheet("font-size: 15px;")
        pd_layout.addWidget(pd_icon, 0, 0)
        pd_layout.addWidget(QLabel("PD1-PD5"), 0, 1)

        temp_group = QGroupBox("Temperature Readings")
        temp_layout = QGridLayout(temp_group)
        temp_layout.setContentsMargins(6, 2, 6, 3)
        temp_layout.setVerticalSpacing(2)
        temp_icon = QLabel("🌡")
        temp_icon.setStyleSheet("font-size: 15px;")
        temp_layout.addWidget(temp_icon, 0, 0)
        temp_layout.addWidget(QLabel("T1-T4"), 0, 1)

        self.pd_labels: list[QLabel] = []
        self.temp_labels: list[QLabel] = []
        self.current_labels: list[QLabel] = []

        for i in range(5):
            title = QLabel(f"PD{i + 1}")
            value = QLabel("--")
            value.setStyleSheet("font-size: 13px; font-weight: 700;")
            pd_layout.addWidget(title, i + 1, 0)
            pd_layout.addWidget(value, i + 1, 1)
            self.pd_labels.append(value)

        for i in range(4):
            title = QLabel(f"T{i + 1} (C)")
            value = QLabel("--")
            value.setStyleSheet("font-size: 13px; font-weight: 700;")
            temp_layout.addWidget(title, i + 1, 0)
            temp_layout.addWidget(value, i + 1, 1)
            self.temp_labels.append(value)

        top_row.addWidget(pd_group, 1)
        top_row.addWidget(temp_group, 1)
        layout.addLayout(top_row)

        currents_group = QGroupBox("Currents (A)")
        currents_layout = QGridLayout(currents_group)
        currents_layout.setContentsMargins(6, 2, 6, 3)
        currents_layout.setVerticalSpacing(2)
        for i in range(3):
            title = QLabel(f"ISET_RT[{i}]")
            value = QLabel("--")
            value.setStyleSheet("font-size: 13px; font-weight: 800;")
            currents_layout.addWidget(title, i, 0)
            currents_layout.addWidget(value, i, 1)
            self.current_labels.append(value)
        layout.addWidget(currents_group)

        return box

    def _create_log_panel(self) -> QWidget:
        # No outer QGroupBox title — the CollapsibleGroupBox wrapper
        # provides the "Logs" label.
        box = QWidget()
        layout = QVBoxLayout(box)
        layout.setContentsMargins(0, 0, 0, 0)
        # Sequence-state line lives here so it sits with the logs rather
        # than pushing down the always-visible Controls box.
        if not hasattr(self, "sequence_state_value"):
            self.sequence_state_value = QLabel("Sequence: IDLE")
            self.sequence_state_value.setStyleSheet("font-size: 11px; font-weight: 700;")
        layout.addWidget(self.sequence_state_value)
        self.log_text = QPlainTextEdit()
        self.log_text.setReadOnly(True)
        # Keep the last 1000 lines (as the ALS panel does); unbounded, the
        # document grew for as long as the dashboard ran.
        self.log_text.setMaximumBlockCount(1000)
        layout.addWidget(self.log_text)
        return box

    def _append_log(self, message: str) -> None:
        self.log_text.appendPlainText(message)
        scrollbar = self.log_text.verticalScrollBar()
        scrollbar.setValue(scrollbar.maximum())

    def _set_status_message(self, message: str) -> None:
        self.statusBar().showMessage(message, 5000)

    def _toggle_serial_connection(self):
        is_connected = self.connection_state_value.text().strip().upper() == "CONNECTED"
        try:
            ok, message = (
                self.client.com_disconnect() if is_connected else self.client.com_connect()
            )
            if not ok and message.lower().startswith("unknown command"):
                # A server that predates COM_CONNECT / COM_DISCONNECT.
                ok = (
                    self.client.disconnect_serial() if is_connected
                    else self.client.connect_serial()
                )
                message = "request rejected"
            if ok:
                self._set_status_message(
                    "Serial disconnect requested" if is_connected else "Serial connection requested"
                )
            else:
                # e.g. the server refuses a disconnect while a sequence runs.
                self._append_log(f"ERROR toggle serial: {message}")
                self._set_status_message(f"Serial request refused: {message}")
        except Exception as exc:
            self._append_log(f"ERROR toggle serial: {exc}")

    def _update_connection_button(self, connection_state: str) -> None:
        is_connected = connection_state.upper() == "CONNECTED"
        if is_connected:
            self.serial_connect_button.setText("Disconnect Serial")
            set_style(
                self.serial_connect_button,
                "background-color: #b54747; color: #ffffff; border-radius: 8px; padding: 4px 10px; font-weight: 700;",
            )
        else:
            self.serial_connect_button.setText("Connect Serial")
            set_style(
                self.serial_connect_button,
                "background-color: #2f7d50; color: #ffffff; border-radius: 8px; padding: 4px 10px; font-weight: 700;",
            )

    def _update_laser_button(self) -> None:
        # The toggle button has been replaced by the clickable Laser Enable
        # status dot; this is kept as a no-op so existing call sites stay valid.
        return

    def _toggle_laser_enable(self) -> None:
        self._set_laser_enable(not self._laser_enabled)

    def _toggle_stability_mode(self) -> None:
        self._set_stability_mode(not self._stability_enabled)

    def _set_laser_enable(self, enabled: bool):
        try:
            if self.client.set_laser_enable(enabled):
                self._set_status_message(f"Laser enable set to {enabled}")
                self._laser_enabled = enabled
                self._update_laser_button()
        except Exception as exc:
            self._append_log(f"ERROR set enable: {exc}")

    def _set_stability_mode(self, enabled: bool):
        try:
            if self.client.set_stability_mode(enabled):
                self._set_status_message(f"Stability mode set to {enabled}")
                self._stability_enabled = enabled
                self.stability_dot.set_status(enabled)
        except Exception as exc:
            self._append_log(f"ERROR set stability: {exc}")

    def _update_current_edit_mode(self) -> None:
        is_editing = self.current_edit_checkbox.isChecked()
        self.current_display_label.setVisible(not is_editing)
        self.current_input.setVisible(is_editing)
        self.current_submit_hint.setVisible(is_editing)
        if is_editing:
            current_text = self.current_display_label.text().replace(" A", "").strip()
            if current_text == "unknown":
                self.current_input.clear()
            elif current_text and current_text != "--":
                self.current_input.setText(current_text)
            self.current_input.selectAll()
            self.current_input.setFocus()

    def _on_current_edit_toggled(self, state) -> None:
        self._update_current_edit_mode()

    def _submit_working_current(self):
        text = self.current_input.text().strip()
        if not text:
            return
        try:
            value = float(text)
        except ValueError:
            self._set_status_message("Current must be numeric")
            return

        try:
            if self.client.set_working_current(value):
                self._set_status_message(f"Working current set to {value:.2f} A")
                self.current_edit_checkbox.setChecked(False)
        except Exception as exc:
            self._append_log(f"ERROR set current: {exc}")

    def _start_startup(self):
        try:
            if self.client.run_startup_sequence():
                self._set_status_message("Turn-on sequence started")
        except Exception as exc:
            self._append_log(f"ERROR startup sequence: {exc}")

    def _start_shutdown(self):
        try:
            if self.client.run_shutdown_sequence():
                self._set_status_message("Turn-off sequence started")
        except Exception as exc:
            self._append_log(f"ERROR shutdown sequence: {exc}")

    def _interrupt_sequence(self):
        try:
            if self.client.interrupt_sequence():
                self._set_status_message("Interrupt requested")
        except Exception as exc:
            self._append_log(f"ERROR interrupt sequence: {exc}")

    def _open_settings(self):
        # Prefer a fresh value straight from the server so the dialog reflects
        # what's actually persisted; fall back to the last snapshot value.
        current_value = self._ramp_up_endpoint_a
        if self.client is not None:
            try:
                current_value = self.client.get_ramp_endpoint()
                self._ramp_up_endpoint_a = current_value
            except Exception as exc:
                self._append_log(f"ERROR read ramp endpoint: {exc}")

        value, ok = QInputDialog.getDouble(
            self,
            "Settings",
            "Ramp-up endpoint (A):",
            current_value,
            0.0,
            655.35,
            2,
        )
        if not ok:
            return
        if self.client is None:
            self._set_status_message("Not connected to server")
            return
        try:
            if self.client.set_ramp_endpoint(value):
                self._ramp_up_endpoint_a = value
                self._set_status_message(f"Ramp-up endpoint set to {value:.2f} A")
        except Exception as exc:
            self._append_log(f"ERROR set ramp endpoint: {exc}")

    def _set_server_conn_button_state(self, state: str) -> None:
        """Update the server TCP connection button appearance.

        state: 'searching' | 'connected' | 'lost'
        """
        if state == "connected" and self.client is not None:
            text = f"Server: {self.client.host}:{self.client.port}"
            style = "background-color: #2ba363; color: #ffffff; border-radius: 8px; padding: 4px 10px; font-weight: 700;"
        elif state == "lost":
            text = "Server: lost \u2014 click to retry"
            style = "background-color: #b54747; color: #ffffff; border-radius: 8px; padding: 4px 10px; font-weight: 700;"
        else:
            text = "Server: searching\u2026"
            style = "background-color: #8c959e; color: #ffffff; border-radius: 8px; padding: 4px 10px; font-weight: 700;"
        self.server_conn_button.setText(text)
        set_style(self.server_conn_button, style)

    def _retry_server_connection(self) -> None:
        """Force immediate server rediscovery when the user clicks the connection button."""
        self.client = None
        self._set_server_conn_button_state("searching")
        self._sync_remote_state()

    def _sync_remote_state(self) -> None:
        # All network round-trips happen on QThreadPool so the GUI thread
        # never stalls on socket I/O — this is what keeps the dashboard
        # smooth while moving windows.
        if self._remote_poll_in_flight or self._remote_connect_in_flight:
            return

        if self.client is None:
            self._remote_connect_in_flight = True

            def _build():
                return PrecilaserGuiClient(discovery_timeout=0.1)

            def _build_done(result, exc):
                self._remote_connect_in_flight = False
                if exc is not None:
                    self._remote_state_failed.emit(str(exc))
                else:
                    self.client = result
                    # Trigger an immediate fetch on the GUI thread.
                    self._remote_state_failed.emit("")  # clears error
            QThreadPool.globalInstance().start(_BgCall(_build, _build_done))
            return

        self._remote_poll_in_flight = True
        client = self.client
        next_idx = self._next_log_index

        def _fetch():
            snap = client.get_snapshot()
            log_count = int(snap.get("log_count", next_idx)) if isinstance(snap, dict) else next_idx
            logs_payload = None
            if log_count > next_idx:
                logs_payload = client.get_logs_since(next_idx)
            return (snap, logs_payload)

        def _done(result, exc):
            if exc is not None:
                self._remote_state_failed.emit(str(exc))
            else:
                snap, logs_payload = result
                self._remote_state_ready.emit(snap, logs_payload)

        QThreadPool.globalInstance().start(_BgCall(_fetch, _done))

    # ---- GUI-thread completion slots --------------------------------- #

    def _on_remote_state_ready(self, snapshot, logs_payload) -> None:
        self._remote_poll_in_flight = False
        self._set_server_conn_button_state("connected")
        self._apply_snapshot(snapshot)
        if logs_payload is not None:
            for msg in logs_payload.get("messages", []):
                self._append_log(str(msg))
            self._next_log_index = int(
                logs_payload.get("next_index", self._next_log_index)
            )
        self._last_remote_error = None

    def _on_remote_state_failed(self, err: str) -> None:
        self._remote_poll_in_flight = False
        if not err:
            # Connect succeeded; let the next tick fetch the snapshot.
            self._set_server_conn_button_state("connected")
            return
        if err != self._last_remote_error:
            self._append_log(f"ERROR remote sync: {err}")
            self._last_remote_error = err
        # Null the client so the next tick triggers full rediscovery.
        self.client = None
        self._set_server_conn_button_state("lost")
        self._show_unknown()

    def _show_unknown(self) -> None:
        """No connection to the laser: it may be on, so show neither the last
        values nor OFF.  The two clickable lights wait for a known state."""
        for dot in self._status_dots:
            dot.set_status(None)
        self.laser_enable_dot.setEnabled(False)
        self.stability_dot.setEnabled(False)
        for label in (*self.pd_labels, *self.temp_labels, *self.current_labels):
            label.setText("--")
        if not self.current_edit_checkbox.isChecked():
            self.current_display_label.setText("unknown")

    def _sync_logs(self, log_count: int) -> None:
        # Kept as a no-op for callers; log syncing now piggy-backs on
        # the background snapshot fetch in ``_sync_remote_state``.
        return

    @staticmethod
    def _fmt_value(value: Any, precision: int = 2) -> str:
        if isinstance(value, float):
            if math.isnan(value):
                return "nan"
            return f"{value:.{precision}f}"
        return str(value)

    def _show_status(self, status: dict[str, Any]) -> None:
        self.pd_ok_dot.set_status(bool(status.get("pd_ok", False)))
        self.temp_ok_dot.set_status(bool(status.get("temperature_ok", False)))
        self._laser_enabled = bool(status.get("laser_enabled", False))
        self._stability_enabled = bool(status.get("power_stability_enabled", False))
        self.laser_enable_dot.set_status(self._laser_enabled)
        self.stability_dot.set_status(self._stability_enabled)
        self.laser_enable_dot.setEnabled(True)
        self.stability_dot.setEnabled(True)
        self._update_laser_button()

        pd_values = status.get("pd_values", [])
        for i, label in enumerate(self.pd_labels):
            value = pd_values[i] if i < len(pd_values) else float("nan")
            label.setText(self._fmt_value(value, precision=1))

        temperatures = status.get("temperatures_c", [])
        for i, label in enumerate(self.temp_labels):
            value = temperatures[i] if i < len(temperatures) else float("nan")
            label.setText(self._fmt_value(value, precision=2))

        stage_currents = status.get("stage_currents_a", [])
        for i, label in enumerate(self.current_labels):
            if i < len(stage_currents):
                label.setText(f"{float(stage_currents[i]):.2f}")
            elif i == 0:
                label.setText(f"{float(status.get('working_current_a', 0.0)):.2f}")
            else:
                label.setText("--")

        if not self.current_edit_checkbox.isChecked():
            if stage_currents:
                total_current_a = sum(float(c) for c in stage_currents)
            else:
                total_current_a = float(status.get("working_current_a", 0.0))
            self.current_display_label.setText(f"{total_current_a:.2f} A")

    def _apply_snapshot(self, snapshot: dict[str, Any]) -> None:
        status = snapshot.get("status", {})
        sequence = snapshot.get("sequence", {})

        connection_state = str(status.get("connection_state", "DISCONNECTED"))
        self.connection_state_value.setText(connection_state)
        self._update_connection_button(connection_state)

        if connection_state.upper() == "CONNECTED":
            self._show_status(status)
        else:
            self._show_unknown()

        if "ramp_up_endpoint_a" in snapshot:
            try:
                self._ramp_up_endpoint_a = float(snapshot["ramp_up_endpoint_a"])
            except (TypeError, ValueError):
                pass

        seq_state = str(sequence.get("state", "IDLE"))
        seq_type = str(sequence.get("type") or "-")
        self.sequence_state_value.setText(f"Sequence: {seq_state} ({seq_type})")
        self.interrupt_button.setVisible(seq_state == "RUNNING")

    def closeEvent(self, event):
        self.status_timer.stop()
        return super().closeEvent(event)

    def eventFilter(self, obj, event):  # noqa: N802 (Qt API)
        # Re-anchor the Current-box Edit checkbox to the top-right of the
        # group box title strip after every resize / show.
        from PyQt6.QtCore import QEvent  # noqa: PLC0415
        status_box = getattr(self, "_status_box", None)
        if status_box is not None and obj is status_box and event.type() in (
            QEvent.Type.Resize, QEvent.Type.Show,
        ):
            self._relayout_status_dots(
                self._status_columns_for_width(status_box.width())
            )
        anchor = getattr(self, "_current_edit_anchor", None)
        cb = getattr(self, "current_edit_checkbox", None)
        if anchor is not None and cb is not None and obj is anchor and event.type() in (
            QEvent.Type.Resize, QEvent.Type.Show, QEvent.Type.Move,
        ):
            cb.adjustSize()
            margin = 12
            x = anchor.width() - cb.width() - margin
            y = 0
            cb.move(max(0, x), y)
            cb.raise_()
        return super().eventFilter(obj, event)



def main():
    app = QApplication(sys.argv)
    window = PrecilaserControlGUI()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
